import os
import csv
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

import torchvision.models as models
from pytorch_msssim import ssim
import torch.nn.functional as F

# --- 1. 导入自定义模块 ---
try:
    from dataset_hdr import HDRDataset
    from SwinIR_main.models.network_swinir import SwinIR
except ImportError as e:
    raise ImportError(f"导入失败: {e}。请确保相关文件在当前目录下。")


# --- 2. HDR 专用损失函数（稳定版） --- 改成加入 L1 + VGG + SSIM loss----gai cheng an bu jia qiang
class DarkWeightedL1VGGSSIMLoss(nn.Module):
    def __init__(
        self,
        mu=5000,
        lambda_l1=1.0,
        lambda_vgg=0.05,
        lambda_ssim=0.2,
        gamma=2.0,
        p=2.0
    ):
        super().__init__()

        self.mu = mu
        self.lambda_l1 = lambda_l1
        self.lambda_vgg = lambda_vgg
        self.lambda_ssim = lambda_ssim
        self.gamma = gamma
        self.p = p

        self.l1 = nn.L1Loss(reduction="none")

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES)
        self.vgg_features = vgg.features[:16].eval()

        for param in self.vgg_features.parameters():
            param.requires_grad = False

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def tone_map(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = torch.clamp(x, 0.0, 1.0)
        return torch.log1p(self.mu * x) / np.log1p(self.mu)

    def normalize_vgg(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def luminance(self, x):
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]
        return 0.299 * r + 0.587 * g + 0.114 * b

    def forward(self, pred, gt):
        pred_t = self.tone_map(pred)
        gt_t = self.tone_map(gt)

        # 暗部权重图：gt 越暗，权重越大
        lum = self.luminance(gt_t)
        weight = 1.0 + self.gamma * torch.pow(1.0 - lum, self.p)

        # 防止权重过大导致训练不稳定
        weight = torch.clamp(weight, 1.0, 3.0)

        l1_map = self.l1(pred_t, gt_t)
        weighted_l1 = (l1_map * weight).mean()

        ssim_loss = 1.0 - ssim(
            pred_t,
            gt_t,
            data_range=1.0,
            size_average=True
        )

        pred_vgg = self.normalize_vgg(pred_t)
        gt_vgg = self.normalize_vgg(gt_t)

        vgg_loss = F.l1_loss(
            self.vgg_features(pred_vgg),
            self.vgg_features(gt_vgg)
        )

        total_loss = (
            self.lambda_l1 * weighted_l1 +
            self.lambda_vgg * vgg_loss +
            self.lambda_ssim * ssim_loss
        )

        return total_loss

# --- 3. 工具函数 ---
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def check_path_exists(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 不存在: {path}")


def save_checkpoint(state, path):
    torch.save(state, path)


# --- 4. 分块推理函数：解决验证整图 OOM ---
def forward_chop(model, x, scale=1, shave=16, min_size=128 * 128, use_amp=True):
    """
    对大图做递归分块推理，降低验证显存占用。
    x: [1, C, H, W]
    返回: [1, C, H, W]
    """
    b, c, h, w = x.size()
    assert b == 1, "forward_chop 当前仅支持 batch_size=1"

    # 小图直接推理
    if h * w <= min_size:
        with autocast(device_type=x.device.type, enabled=use_amp):
            return model(x)

    h_half, w_half = h // 2, w // 2
    h_size, w_size = h_half + shave, w_half + shave

    top = slice(0, h_size)
    bottom = slice(h - h_size, h)
    left = slice(0, w_size)
    right = slice(w - w_size, w)

    x_chops = [
        x[:, :, top, left],       # 左上
        x[:, :, top, right],      # 右上
        x[:, :, bottom, left],    # 左下
        x[:, :, bottom, right],   # 右下
    ]

    y_chops = []
    for patch in x_chops:
        _, _, ph, pw = patch.size()
        if ph * pw <= min_size:
            with autocast(device_type=x.device.type, enabled=use_amp):
                y = model(patch)
        else:
            y = forward_chop(
                model=model,
                x=patch,
                scale=scale,
                shave=shave,
                min_size=min_size,
                use_amp=use_amp
            )
        y_chops.append(y)

    h_out, w_out = h * scale, w * scale
    h_half_out, w_half_out = h_half * scale, w_half * scale
    h_size_out, w_size_out = h_size * scale, w_size * scale

    output = x.new_zeros((b, y_chops[0].size(1), h_out, w_out))

    # 左上
    output[:, :, 0:h_half_out, 0:w_half_out] = y_chops[0][:, :, 0:h_half_out, 0:w_half_out]

    # 右上
    output[:, :, 0:h_half_out, w_half_out:w_out] = y_chops[1][:, :, 0:h_half_out,
                                                               w_size_out - (w_out - w_half_out):w_size_out]

    # 左下
    output[:, :, h_half_out:h_out, 0:w_half_out] = y_chops[2][:, :,
                                                               h_size_out - (h_out - h_half_out):h_size_out,
                                                               0:w_half_out]

    # 右下
    output[:, :, h_half_out:h_out, w_half_out:w_out] = y_chops[3][:, :,
                                                                   h_size_out - (h_out - h_half_out):h_size_out,
                                                                   w_size_out - (w_out - w_half_out):w_size_out]

    return output


# --- 5. 验证函数：计算指标 + 保存结果图 + OOM 自动退回分块推理 ---
def validate(model, val_loader, device, epoch, use_amp=True, mu=5000, save_count=3):
    model.eval()
    psnr_list = []
    ssim_list = []

    save_dir = os.path.join('results_finetune', f'epoch_{epoch}')
    os.makedirs(save_dir, exist_ok=True)

    def tone_map_np(x):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = np.clip(x, 0.0, 1.0)
        return np.log1p(mu * x) / np.log1p(mu)

    with torch.inference_mode():
        for i, data in enumerate(tqdm(val_loader, desc='Validating', leave=False)):
            sdr = data['SDR'].to(device, non_blocking=True)
            hdr = data['HDR'].to(device, non_blocking=True)

            try:
                with autocast(device_type=device.type, enabled=use_amp):
                    output = model(sdr)
            except torch.OutOfMemoryError:
                print(f"[警告] 第 {i} 张验证图整图推理显存不足，切换为分块推理。")
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

                output = forward_chop(
                    model=model,
                    x=sdr,
                    scale=1,
                    shave=16,
                    min_size=96 * 96,
                    use_amp=use_amp
                )

            output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)

            pred_raw = output[0].detach().cpu().numpy().transpose(1, 2, 0)
            gt_raw = hdr[0].detach().cpu().numpy().transpose(1, 2, 0)
            sdr_raw = sdr[0].detach().cpu().numpy().transpose(1, 2, 0)

            pred_t = tone_map_np(pred_raw).clip(0, 1)
            gt_t = tone_map_np(gt_raw).clip(0, 1)

            psnr_val = psnr_func(gt_t, pred_t, data_range=1.0)

            if pred_t.ndim == 3 and pred_t.shape[2] > 1:
                ssim_val = ssim_func(gt_t, pred_t, data_range=1.0, channel_axis=2)
            else:
                if pred_t.ndim == 3 and pred_t.shape[2] == 1:
                    pred_t_2d = pred_t[:, :, 0]
                    gt_t_2d = gt_t[:, :, 0]
                else:
                    pred_t_2d = pred_t
                    gt_t_2d = gt_t
                ssim_val = ssim_func(gt_t_2d, pred_t_2d, data_range=1.0)

            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)

            # 保存前 save_count 张图
            if i < save_count:
                save_pred = (pred_t * 255.0).round().astype(np.uint8)
                save_gt = (gt_t * 255.0).round().astype(np.uint8)
                save_sdr = (np.clip(sdr_raw, 0, 1) * 255.0).round().astype(np.uint8)

                if save_pred.ndim == 3 and save_pred.shape[2] == 3:
                    save_pred = cv2.cvtColor(save_pred, cv2.COLOR_RGB2BGR)
                if save_gt.ndim == 3 and save_gt.shape[2] == 3:
                    save_gt = cv2.cvtColor(save_gt, cv2.COLOR_RGB2BGR)
                if save_sdr.ndim == 3 and save_sdr.shape[2] == 3:
                    save_sdr = cv2.cvtColor(save_sdr, cv2.COLOR_RGB2BGR)

                comparison = np.hstack((save_sdr, save_pred, save_gt))

                file_name = data['name'][0] if 'name' in data else f'sample_{i}.png'
                stem = os.path.splitext(file_name)[0]

                save_path = os.path.join(save_dir, f'{i:02d}_{stem}.png')
                cv2.imwrite(save_path, comparison)

                pred_16 = np.clip(pred_raw, 0, 1)
                pred_16 = (pred_16 * 65535.0).round().astype(np.uint16)

                if pred_16.ndim == 3 and pred_16.shape[2] == 3:
                    pred_16 = cv2.cvtColor(pred_16, cv2.COLOR_RGB2BGR)

                cv2.imwrite(os.path.join(save_dir, f'{i:02d}_{stem}_pred16.png'), pred_16)

            if device.type == 'cuda':
                torch.cuda.empty_cache()

    mean_psnr = float(np.mean(psnr_list)) if len(psnr_list) > 0 else 0.0
    mean_ssim = float(np.mean(ssim_list)) if len(ssim_list) > 0 else 0.0
    return mean_psnr, mean_ssim


# --- 6. 训练主函数 ---
def train():
    # ----------------------------
    # A. 基础配置
    # ----------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    BATCH_SIZE = 1
    PATCH_SIZE = 128
    EPOCHS = 20
    LR = 5e-6
    VAL_INTERVAL = 5
    SAVE_INTERVAL = 5
    NUM_WORKERS = 0
    PIN_MEMORY = device.type == 'cuda'
    VAL_IMAGE_COUNT = 1
    MU = 5000

    train_amp = False
    val_amp = True


    # 数据路径
    base_data_path = r'F:\SDR2HDR_Research\data\HDRTV'
    train_sdr_path = os.path.join(base_data_path, r'training_set\train_sdr')
    train_hdr_path = os.path.join(base_data_path, r'training_set\train_hdr')
    test_sdr_path = os.path.join(base_data_path, r'test_set\test_sdr')
    test_hdr_path = os.path.join(base_data_path, r'test_set\test_hdr')

    checkpoint_dir = 'checkpoints_dark_weight'
    log_dir = 'logs/swinir_hdr_dark_weight'
    csv_path = 'training_log_dark_weight.csv'

    resume_path = os.path.join(checkpoint_dir, 'swinir_hdr_latest.pth')
    best_model_path = os.path.join(checkpoint_dir, 'swinir_hdr_best.pth')

    ensure_dir(checkpoint_dir)
    ensure_dir(log_dir)
    ensure_dir('results')

    check_path_exists(train_sdr_path, '训练集 SDR 路径')
    check_path_exists(train_hdr_path, '训练集 HDR 路径')
    check_path_exists(test_sdr_path, '测试集 SDR 路径')
    check_path_exists(test_hdr_path, '测试集 HDR 路径')

    print(f"==> 使用设备: {device}")
    print(f"==> 训练 AMP: {'开启' if train_amp else '关闭'}")
    print(f"==> 验证 AMP: {'开启' if val_amp else '关闭'}")

    # ----------------------------
    # B. 日志记录
    # ----------------------------
    writer = SummaryWriter(log_dir)

    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(['epoch', 'avg_loss', 'val_psnr', 'val_ssim', 'lr'])

    # ----------------------------
    # C. 模型初始化
    # ----------------------------
    model = SwinIR(
        upscale=1,
        in_chans=3,
        img_size=PATCH_SIZE,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=90,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler='',
        resi_connection='1conv'
    ).to(device)
#微调
    finetune_weight = r'checkpoints_finetune\swinir_hdr_best.pth'

    if os.path.exists(finetune_weight):
        print(f"==> 加载 baseline best 模型进行微调: {finetune_weight}")
        state_dict = torch.load(finetune_weight, map_location=device)
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"找不到微调初始权重: {finetune_weight}")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = DarkWeightedL1VGGSSIMLoss(
        mu=MU,
        lambda_l1=1.0,
        lambda_vgg=0.05,
        lambda_ssim=0.2,
        gamma=2.0,
        p=2.0
    ).to(device)
    scaler = GradScaler(enabled=train_amp)

    # ----------------------------
    # D. 断点续训(原来的
    # ----------------------------
    # start_epoch = 0
    # best_psnr = None
    # latest_state = None

    # if os.path.exists(resume_path):
    #     print(f"==> 检测到断点文件: {resume_path}")
    #     checkpoint = torch.load(resume_path, map_location=device)
    #
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    #
    #     start_epoch = checkpoint.get('epoch', 0)
    #     best_psnr = checkpoint.get('best_psnr', None)
    #
    #     print(f"==> 已恢复训练，将从 Epoch {start_epoch + 1} 开始")
    #     print(f"==> 当前最佳 PSNR: {best_psnr if best_psnr is not None else 'N/A'}")

    # ----------------------------
    # D. 断点续训 / 微调初始化
    # ----------------------------
    start_epoch = 0
    best_psnr = None
    latest_state = None

    # 1. 优先从 finetune 的 latest 断点继续
    if os.path.exists(resume_path):
        print(f"==> 检测到 finetune 断点文件: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            start_epoch = checkpoint.get('epoch', 0)
            best_psnr = checkpoint.get('best_psnr', None)

            print(f"==> 已恢复 finetune，将从 Epoch {start_epoch + 1} 开始")
            print(f"==> 当前 finetune 最佳 PSNR: {best_psnr if best_psnr is not None else 'N/A'}")
        else:
            print("⚠️ latest.pth 不是完整 checkpoint，跳过断点续训。")

    # 2. 如果没有 finetune 断点，就加载 baseline best 作为微调起点
    if start_epoch == 0:
        finetune_weight = r'checkpoints\swinir_hdr_best_baseline.pth'

        if os.path.exists(finetune_weight):
            print(f"==> 加载 baseline best 模型进行微调: {finetune_weight}")
            state_dict = torch.load(finetune_weight, map_location=device)
            model.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(f"找不到微调初始权重: {finetune_weight}")

    # ----------------------------
    # E. 数据准备
    # ----------------------------
    train_set = HDRDataset(
        sdr_dir=train_sdr_path,
        hdr_dir=train_hdr_path,
        patch_size=PATCH_SIZE,
        is_train=True
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=True,
        persistent_workers=False
    )

    full_val_set = HDRDataset(
        sdr_dir=test_sdr_path,
        hdr_dir=test_hdr_path,
        patch_size=None,
        is_train=False
    )

    val_indices = list(range(min(VAL_IMAGE_COUNT, len(full_val_set))))
    val_subset = Subset(full_val_set, val_indices)

    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY
    )

    print(f"==> 训练集大小: {len(train_set)}")
    print(f"==> 验证集大小: {len(val_subset)}")

    # ----------------------------
    # F. 训练循环
    # ----------------------------
    try:
        for epoch in range(start_epoch, EPOCHS):
            model.train()
            epoch_loss = 0.0

            loop = tqdm(train_loader, leave=True, desc=f"Epoch [{epoch + 1}/{EPOCHS}]")

            for data in loop:
                sdr = data['SDR'].to(device, non_blocking=True)
                hdr = data['HDR'].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                # 训练阶段关闭 AMP，优先稳定
                pred = model(sdr)

                # 检查输出
                if not torch.isfinite(pred).all():
                    print(f"[错误] Epoch {epoch + 1} 预测输出出现 nan/inf")
                    print("sdr range:", sdr.min().item(), sdr.max().item())
                    print("hdr range:", hdr.min().item(), hdr.max().item())
                    print("pred(min,max) after nan_to_num:",
                          torch.nan_to_num(pred).min().item(),
                          torch.nan_to_num(pred).max().item())
                    raise ValueError("pred contains nan or inf")

                loss = criterion(pred, hdr)

                if not torch.isfinite(loss):
                    print(f"[错误] Epoch {epoch + 1} loss 出现 nan/inf")
                    print("sdr range:", sdr.min().item(), sdr.max().item())
                    print("hdr range:", hdr.min().item(), hdr.max().item())
                    print("pred(min,max) after nan_to_num:",
                          torch.nan_to_num(pred).min().item(),
                          torch.nan_to_num(pred).max().item())
                    raise ValueError("loss is nan or inf")

                loss.backward()

                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                # 检查梯度
                bad_grad = False
                for name, param in model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        print(f"[错误] 梯度出现 nan/inf: {name}")
                        bad_grad = True
                        break

                if bad_grad:
                    raise ValueError("gradient contains nan or inf")

                optimizer.step()

                loss_value = loss.item()
                epoch_loss += loss_value
                loop.set_postfix(loss=f"{loss_value:.6f}")

            avg_loss = epoch_loss / len(train_loader)
            current_lr = optimizer.param_groups[0]['lr']

            cur_psnr, cur_ssim = None, None

            if (epoch + 1) % VAL_INTERVAL == 0:
                print(f"\n[验证] 正在计算第 {epoch + 1} 轮指标并保存结果图...")
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

                cur_psnr, cur_ssim = validate(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    epoch=epoch + 1,
                    use_amp=val_amp,
                    mu=MU,
                    save_count=3
                )
                print(f" >> PSNR: {cur_psnr:.4f} dB, SSIM: {cur_ssim:.6f}")

                writer.add_scalar('Metrics/PSNR', cur_psnr, epoch + 1)
                writer.add_scalar('Metrics/SSIM', cur_ssim, epoch + 1)

                if best_psnr is None or cur_psnr > best_psnr:
                    best_psnr = cur_psnr
                    torch.save(model.state_dict(), best_model_path)
                    print(f"==> 已更新最佳模型: {best_model_path} (PSNR={best_psnr:.4f})")

            scheduler.step()

            writer.add_scalar('Loss/Train', avg_loss, epoch + 1)
            writer.add_scalar('Learning_Rate', current_lr, epoch + 1)

            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                csv_writer = csv.writer(f)
                csv_writer.writerow([
                    epoch + 1,
                    avg_loss,
                    '' if cur_psnr is None else cur_psnr,
                    '' if cur_ssim is None else cur_ssim,
                    current_lr
                ])

            latest_state = {
                'epoch': epoch + 1,
                'best_psnr': best_psnr,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }
            save_checkpoint(latest_state, resume_path)

            if (epoch + 1) % SAVE_INTERVAL == 0:
                backup_path = os.path.join(checkpoint_dir, f'swinir_hdr_epoch_{epoch + 1}.pth')
                torch.save(model.state_dict(), backup_path)
                print(f"==> 已保存阶段模型: {backup_path}")

            best_psnr_str = f"{best_psnr:.4f}" if best_psnr is not None else "N/A"
            print(
                f"[Epoch {epoch + 1}/{EPOCHS}] "
                f"Loss: {avg_loss:.6f}, "
                f"LR: {current_lr:.8f}, "
                f"Best PSNR: {best_psnr_str}"
            )

    except KeyboardInterrupt:
        print("\n[中断] 检测到手动停止。")
        if latest_state is not None:
            save_checkpoint(latest_state, resume_path)
            print(f"==> 最新进度已保存到: {resume_path}")
        else:
            print("==> 当前尚无可保存的训练状态。")
    finally:
        writer.close()
        print("==> TensorBoard Writer 已关闭。")


if __name__ == '__main__':
    train()