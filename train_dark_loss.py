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


# ============================================================
# 1. 导入自定义模块
# ============================================================

try:
    from dataset_hdr import HDRDataset
    from SwinIR_main.models.network_swinir import SwinIR
except ImportError as e:
    raise ImportError(f"导入失败: {e}。请确保相关文件在当前目录下。")


# ============================================================
# 2. L1 + VGG + SSIM + Dark Loss
# ============================================================

class L1VGGSSIMDarkLoss(nn.Module):
    def __init__(
        self,
        mu=5000,
        lambda_l1=1.0,
        lambda_vgg=0.05,
        lambda_ssim=0.2,
        lambda_dark=0.5,
        dark_threshold=0.15,
        eps=1e-6
    ):
        super().__init__()

        self.mu = mu
        self.lambda_l1 = lambda_l1
        self.lambda_vgg = lambda_vgg
        self.lambda_ssim = lambda_ssim
        self.lambda_dark = lambda_dark
        self.dark_threshold = dark_threshold
        self.eps = eps

        self.l1 = nn.L1Loss()

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES)
        self.vgg_features = vgg.features[:16].eval()

        for p in self.vgg_features.parameters():
            p.requires_grad = False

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
        x = torch.clamp(x, min=0.0, max=1.0)
        return torch.log1p(self.mu * x) / np.log1p(self.mu)

    def normalize_vgg(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def rgb_to_luma(self, x):
        """
        x: [B, 3, H, W], range [0, 1]
        return: [B, 1, H, W]
        """
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]
        return 0.299 * r + 0.587 * g + 0.114 * b

    def dark_l1_loss(self, pred_t, gt_t):
        """
        只在 GT 暗部区域计算 L1。
        暗部 mask 来自 tone-mapped GT，避免模型通过改 mask 逃避损失。
        """
        gt_luma = self.rgb_to_luma(gt_t)
        dark_mask = (gt_luma < self.dark_threshold).float()

        dark_pixel_count = dark_mask.sum()

        if dark_pixel_count.item() < 1:
            return pred_t.new_tensor(0.0)

        abs_error = torch.abs(pred_t - gt_t)

        # dark_mask: [B,1,H,W]，自动广播到 3 个通道
        dark_error = abs_error * dark_mask

        # 乘以 3 是因为 RGB 三通道
        dark_loss = dark_error.sum() / (dark_pixel_count * pred_t.shape[1] + self.eps)

        return dark_loss

    def forward(self, pred, gt):
        pred_t = self.tone_map(pred)
        gt_t = self.tone_map(gt)

        l1_loss = self.l1(pred_t, gt_t)

        ssim_loss = 1.0 - ssim(
            pred_t,
            gt_t,
            data_range=1.0,
            size_average=True
        )

        pred_vgg = self.normalize_vgg(pred_t)
        gt_vgg = self.normalize_vgg(gt_t)

        vgg_loss = self.l1(
            self.vgg_features(pred_vgg),
            self.vgg_features(gt_vgg)
        )

        dark_loss = self.dark_l1_loss(pred_t, gt_t)

        total_loss = (
            self.lambda_l1 * l1_loss +
            self.lambda_vgg * vgg_loss +
            self.lambda_ssim * ssim_loss +
            self.lambda_dark * dark_loss
        )

        loss_dict = {
            "total": total_loss.detach(),
            "l1": l1_loss.detach(),
            "vgg": vgg_loss.detach(),
            "ssim": ssim_loss.detach(),
            "dark": dark_loss.detach()
        }

        return total_loss, loss_dict


# ============================================================
# 3. 工具函数
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def check_path_exists(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 不存在: {path}")


def save_checkpoint(state, path):
    torch.save(state, path)


def safe_name(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return stem.replace(" ", "_")


def tone_map_np(x, mu=5000):
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    return np.log1p(mu * x) / np.log1p(mu)


def rgb_to_luma_np(x):
    return 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]


def calc_dark_psnr(gt_t, pred_t, dark_threshold=0.15):
    gt_luma = rgb_to_luma_np(gt_t)
    dark_mask = gt_luma < dark_threshold

    if np.sum(dark_mask) == 0:
        return np.nan, 0.0

    mse_map = np.mean((gt_t - pred_t) ** 2, axis=2)
    dark_mse = np.mean(mse_map[dark_mask])

    if dark_mse <= 1e-12:
        dark_psnr = 100.0
    else:
        dark_psnr = 10.0 * np.log10(1.0 / dark_mse)

    dark_ratio = float(np.mean(dark_mask))
    return float(dark_psnr), dark_ratio


def calc_dark_mae(gt_t, pred_t, dark_threshold=0.15):
    gt_luma = rgb_to_luma_np(gt_t)
    dark_mask = gt_luma < dark_threshold

    if np.sum(dark_mask) == 0:
        return np.nan

    mae_map = np.mean(np.abs(gt_t - pred_t), axis=2)
    return float(np.mean(mae_map[dark_mask]))


def to_uint8_rgb(x):
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).round().astype(np.uint8)


def rgb_to_bgr(img):
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


# ============================================================
# 4. 分块推理
# ============================================================

def forward_chop(model, x, shave=4, min_size=256 * 256, use_amp=True):
    """
    验证阶段分块推理，避免大图 OOM。
    """
    b, c, h, w = x.size()
    assert b == 1, "forward_chop 当前仅支持 batch_size=1"

    if h * w <= min_size:
        with autocast(device_type=x.device.type, enabled=use_amp):
            return model(x)

    h_half = h // 2
    w_half = w // 2

    h_size = h_half + shave
    w_size = w_half + shave

    top = slice(0, h_size)
    bottom = slice(h - h_size, h)
    left = slice(0, w_size)
    right = slice(w - w_size, w)

    x_chops = [
        x[:, :, top, left],
        x[:, :, top, right],
        x[:, :, bottom, left],
        x[:, :, bottom, right],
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
                shave=shave,
                min_size=min_size,
                use_amp=use_amp
            )

        y_chops.append(y)

    output = x.new_zeros((b, y_chops[0].size(1), h, w))

    output[:, :, 0:h_half, 0:w_half] = y_chops[0][
        :, :, 0:h_half, 0:w_half
    ]

    output[:, :, 0:h_half, w_half:w] = y_chops[1][
        :, :, 0:h_half, w_size - (w - w_half):w_size
    ]

    output[:, :, h_half:h, 0:w_half] = y_chops[2][
        :, :, h_size - (h - h_half):h_size, 0:w_half
    ]

    output[:, :, h_half:h, w_half:w] = y_chops[3][
        :, :,
        h_size - (h - h_half):h_size,
        w_size - (w - w_half):w_size
    ]

    return output


# ============================================================
# 5. 验证函数
# ============================================================

def validate(
    model,
    val_loader,
    device,
    epoch,
    use_amp=True,
    mu=5000,
    save_count=2,
    dark_threshold=0.15,
    save_dir_root="results_dark_loss",
    min_size=256 * 256,
    shave=4
):
    model.eval()

    psnr_list = []
    ssim_list = []
    dark_psnr_list = []
    dark_mae_list = []
    dark_ratio_list = []

    save_dir = os.path.join(save_dir_root, f"epoch_{epoch}")
    ensure_dir(save_dir)

    with torch.inference_mode():
        for i, data in enumerate(tqdm(val_loader, desc="Validating", leave=False)):
            sdr = data["SDR"].to(device, non_blocking=True)
            hdr = data["HDR"].to(device, non_blocking=True)

            output = forward_chop(
                model=model,
                x=sdr,
                shave=shave,
                min_size=min_size,
                use_amp=use_amp
            )

            output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)

            pred_raw = output[0].detach().cpu().numpy().transpose(1, 2, 0)
            gt_raw = hdr[0].detach().cpu().numpy().transpose(1, 2, 0)
            sdr_raw = sdr[0].detach().cpu().numpy().transpose(1, 2, 0)

            pred_t = tone_map_np(pred_raw, mu=mu).clip(0, 1)
            gt_t = tone_map_np(gt_raw, mu=mu).clip(0, 1)

            psnr_val = psnr_func(gt_t, pred_t, data_range=1.0)
            ssim_val = ssim_func(gt_t, pred_t, data_range=1.0, channel_axis=2)

            dark_psnr, dark_ratio = calc_dark_psnr(
                gt_t=gt_t,
                pred_t=pred_t,
                dark_threshold=dark_threshold
            )

            dark_mae = calc_dark_mae(
                gt_t=gt_t,
                pred_t=pred_t,
                dark_threshold=dark_threshold
            )

            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)

            if not np.isnan(dark_psnr):
                dark_psnr_list.append(dark_psnr)

            if not np.isnan(dark_mae):
                dark_mae_list.append(dark_mae)

            dark_ratio_list.append(dark_ratio)

            if i < save_count:
                save_pred = to_uint8_rgb(pred_t)
                save_gt = to_uint8_rgb(gt_t)
                save_sdr = to_uint8_rgb(sdr_raw)

                save_pred_bgr = rgb_to_bgr(save_pred)
                save_gt_bgr = rgb_to_bgr(save_gt)
                save_sdr_bgr = rgb_to_bgr(save_sdr)

                comparison = np.hstack([
                    save_sdr_bgr,
                    save_pred_bgr,
                    save_gt_bgr
                ])

                file_name = data["name"][0] if "name" in data else f"sample_{i}.png"
                stem = safe_name(file_name)

                save_path = os.path.join(save_dir, f"{i:02d}_{stem}.png")
                cv2.imwrite(save_path, comparison)

    mean_psnr = float(np.mean(psnr_list)) if len(psnr_list) > 0 else 0.0
    mean_ssim = float(np.mean(ssim_list)) if len(ssim_list) > 0 else 0.0
    mean_dark_psnr = float(np.mean(dark_psnr_list)) if len(dark_psnr_list) > 0 else 0.0
    mean_dark_mae = float(np.mean(dark_mae_list)) if len(dark_mae_list) > 0 else 0.0
    mean_dark_ratio = float(np.mean(dark_ratio_list)) if len(dark_ratio_list) > 0 else 0.0

    return mean_psnr, mean_ssim, mean_dark_psnr, mean_dark_mae, mean_dark_ratio


# ============================================================
# 6. 构建模型
# ============================================================

def build_swinir(patch_size, device):
    model = SwinIR(
        upscale=1,
        in_chans=3,
        img_size=patch_size,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=90,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="",
        resi_connection="1conv"
    ).to(device)

    return model


def load_model_state(model, weight_path, device):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"找不到权重文件: {weight_path}")

    state = torch.load(weight_path, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state, strict=True)
    print(f"==> 已加载模型权重: {weight_path}")


# ============================================================
# 7. 训练主函数
# ============================================================

def train():
    # ----------------------------
    # A. 基础配置
    # ----------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BATCH_SIZE = 1
    PATCH_SIZE = 128

    # dark loss 是在已有 finetune 上继续微调，不建议太久
    EPOCHS = 10

    # 从较小学习率开始，避免破坏已有好模型
    LR = 5e-6

    VAL_INTERVAL = 1
    SAVE_INTERVAL = 1

    NUM_WORKERS = 0
    PIN_MEMORY = device.type == "cuda"

    # 验证只看前几张，用来观察趋势；最终指标仍然用 test_paper.py 全量测试
    VAL_IMAGE_COUNT = 3
    VAL_SAVE_COUNT = 2

    MU = 5000
    DARK_THRESHOLD = 0.15

    train_amp = False
    val_amp = True

    # Dark Loss 权重
    LAMBDA_L1 = 1.0
    LAMBDA_VGG = 0.05
    LAMBDA_SSIM = 0.2
    LAMBDA_DARK = 0.5

    # 数据路径
    base_data_path = r"F:\SDR2HDR_Research\data\HDRTV"

    train_sdr_path = os.path.join(base_data_path, r"training_set\train_sdr")
    train_hdr_path = os.path.join(base_data_path, r"training_set\train_hdr")

    test_sdr_path = os.path.join(base_data_path, r"test_set\test_sdr")
    test_hdr_path = os.path.join(base_data_path, r"test_set\test_hdr")

    # 本次 dark loss 实验目录
    checkpoint_dir = "checkpoints_dark_loss"
    log_dir = "logs/swinir_hdr_dark_loss"
    result_dir = "results_dark_loss"
    csv_path = "training_log_dark_loss.csv"

    resume_path = os.path.join(checkpoint_dir, "swinir_hdr_latest.pth")

    best_score_model_path = os.path.join(checkpoint_dir, "swinir_hdr_best_score.pth")
    best_dark_model_path = os.path.join(checkpoint_dir, "swinir_hdr_best_dark.pth")
    latest_model_path = os.path.join(checkpoint_dir, "swinir_hdr_latest_model.pth")

    # 重要：从已经测试有效的 L1+VGG+SSIM 模型继续训练
    finetune_weight = r"checkpoints_finetune\swinir_hdr_best.pth"

    ensure_dir(checkpoint_dir)
    ensure_dir(log_dir)
    ensure_dir(result_dir)

    check_path_exists(train_sdr_path, "训练集 SDR 路径")
    check_path_exists(train_hdr_path, "训练集 HDR 路径")
    check_path_exists(test_sdr_path, "测试集 SDR 路径")
    check_path_exists(test_hdr_path, "测试集 HDR 路径")
    check_path_exists(finetune_weight, "L1+VGG+SSIM finetune 权重")

    print("========== Dark Loss Finetune ==========")
    print(f"==> 使用设备: {device}")
    print(f"==> 训练 AMP: {'开启' if train_amp else '关闭'}")
    print(f"==> 验证 AMP: {'开启' if val_amp else '关闭'}")
    print(f"==> 初始权重: {finetune_weight}")
    print(f"==> checkpoint_dir: {checkpoint_dir}")
    print(f"==> EPOCHS: {EPOCHS}")
    print(f"==> LR: {LR}")
    print(f"==> lambda_l1: {LAMBDA_L1}")
    print(f"==> lambda_vgg: {LAMBDA_VGG}")
    print(f"==> lambda_ssim: {LAMBDA_SSIM}")
    print(f"==> lambda_dark: {LAMBDA_DARK}")
    print(f"==> dark_threshold: {DARK_THRESHOLD}")

    # ----------------------------
    # B. 日志
    # ----------------------------

    writer = SummaryWriter(log_dir)

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([
                "epoch",
                "avg_loss",
                "avg_l1_loss",
                "avg_vgg_loss",
                "avg_ssim_loss",
                "avg_dark_loss",
                "val_psnr",
                "val_ssim",
                "val_dark_psnr",
                "val_dark_mae",
                "val_dark_ratio",
                "lr",
                "best_score",
                "best_dark_psnr"
            ])

    # ----------------------------
    # C. 模型、优化器、损失
    # ----------------------------

    model = build_swinir(
        patch_size=PATCH_SIZE,
        device=device
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    criterion = L1VGGSSIMDarkLoss(
        mu=MU,
        lambda_l1=LAMBDA_L1,
        lambda_vgg=LAMBDA_VGG,
        lambda_ssim=LAMBDA_SSIM,
        lambda_dark=LAMBDA_DARK,
        dark_threshold=DARK_THRESHOLD
    ).to(device)

    scaler = GradScaler(enabled=train_amp)

    # ----------------------------
    # D. 断点续训 / 初始加载
    # ----------------------------

    start_epoch = 0
    best_score = None
    best_dark_psnr = None
    latest_state = None

    if os.path.exists(resume_path):
        print(f"==> 检测到 dark loss 断点文件: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            start_epoch = checkpoint.get("epoch", 0)
            best_score = checkpoint.get("best_score", None)
            best_dark_psnr = checkpoint.get("best_dark_psnr", None)

            print(f"==> 已恢复 dark loss 训练，将从 Epoch {start_epoch + 1} 开始")
            print(f"==> 当前 best_score: {best_score if best_score is not None else 'N/A'}")
            print(f"==> 当前 best_dark_psnr: {best_dark_psnr if best_dark_psnr is not None else 'N/A'}")
        else:
            print("⚠️ latest.pth 不是完整 checkpoint，跳过断点续训。")
            load_model_state(model, finetune_weight, device)
    else:
        print("==> 未检测到 dark loss 断点，从 L1+VGG+SSIM finetune 权重开始。")
        load_model_state(model, finetune_weight, device)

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
    print(f"==> 验证子集大小: {len(val_subset)}")
    print("==> 注意：训练中的验证只用于观察趋势，最终结果请使用 test_paper.py 跑完整 117 张。")

    # ----------------------------
    # F. 训练循环
    # ----------------------------

    try:
        for epoch in range(start_epoch, EPOCHS):
            model.train()

            epoch_loss = 0.0
            epoch_l1_loss = 0.0
            epoch_vgg_loss = 0.0
            epoch_ssim_loss = 0.0
            epoch_dark_loss = 0.0

            loop = tqdm(
                train_loader,
                leave=True,
                desc=f"Epoch [{epoch + 1}/{EPOCHS}]"
            )

            for data in loop:
                sdr = data["SDR"].to(device, non_blocking=True)
                hdr = data["HDR"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                if train_amp:
                    with autocast(device_type=device.type, enabled=True):
                        pred = model(sdr)
                        pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
                        loss, loss_dict = criterion(pred, hdr)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()

                else:
                    pred = model(sdr)
                    pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)

                    if not torch.isfinite(pred).all():
                        print(f"[错误] Epoch {epoch + 1} 预测输出出现 nan/inf")
                        print("sdr range:", sdr.min().item(), sdr.max().item())
                        print("hdr range:", hdr.min().item(), hdr.max().item())
                        print(
                            "pred range:",
                            torch.nan_to_num(pred).min().item(),
                            torch.nan_to_num(pred).max().item()
                        )
                        raise ValueError("pred contains nan or inf")

                    loss, loss_dict = criterion(pred, hdr)

                    if not torch.isfinite(loss):
                        print(f"[错误] Epoch {epoch + 1} loss 出现 nan/inf")
                        print("sdr range:", sdr.min().item(), sdr.max().item())
                        print("hdr range:", hdr.min().item(), hdr.max().item())
                        print(
                            "pred range:",
                            torch.nan_to_num(pred).min().item(),
                            torch.nan_to_num(pred).max().item()
                        )
                        raise ValueError("loss is nan or inf")

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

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
                l1_value = loss_dict["l1"].item()
                vgg_value = loss_dict["vgg"].item()
                ssim_value = loss_dict["ssim"].item()
                dark_value = loss_dict["dark"].item()

                epoch_loss += loss_value
                epoch_l1_loss += l1_value
                epoch_vgg_loss += vgg_value
                epoch_ssim_loss += ssim_value
                epoch_dark_loss += dark_value

                loop.set_postfix(
                    total=f"{loss_value:.6f}",
                    dark=f"{dark_value:.6f}"
                )

            num_batches = len(train_loader)

            avg_loss = epoch_loss / num_batches
            avg_l1_loss = epoch_l1_loss / num_batches
            avg_vgg_loss = epoch_vgg_loss / num_batches
            avg_ssim_loss = epoch_ssim_loss / num_batches
            avg_dark_loss = epoch_dark_loss / num_batches

            current_lr = optimizer.param_groups[0]["lr"]

            cur_psnr = None
            cur_ssim = None
            cur_dark_psnr = None
            cur_dark_mae = None
            cur_dark_ratio = None

            if (epoch + 1) % VAL_INTERVAL == 0:
                print(f"\n[验证] 正在计算第 {epoch + 1} 轮指标...")

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                cur_psnr, cur_ssim, cur_dark_psnr, cur_dark_mae, cur_dark_ratio = validate(
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    epoch=epoch + 1,
                    use_amp=val_amp,
                    mu=MU,
                    save_count=VAL_SAVE_COUNT,
                    dark_threshold=DARK_THRESHOLD,
                    save_dir_root=result_dir,
                    min_size=256 * 256,
                    shave=4
                )

                print(
                    f" >> PSNR: {cur_psnr:.4f} dB, "
                    f"SSIM: {cur_ssim:.6f}, "
                    f"Dark PSNR: {cur_dark_psnr:.4f} dB, "
                    f"Dark MAE: {cur_dark_mae:.6f}, "
                    f"Dark Ratio: {cur_dark_ratio:.6f}"
                )

                writer.add_scalar("Metrics/PSNR", cur_psnr, epoch + 1)
                writer.add_scalar("Metrics/SSIM", cur_ssim, epoch + 1)
                writer.add_scalar("Metrics/Dark_PSNR", cur_dark_psnr, epoch + 1)
                writer.add_scalar("Metrics/Dark_MAE", cur_dark_mae, epoch + 1)

                # 综合分数：既考虑整体 PSNR，也考虑暗部 PSNR
                # 这里只用于训练期间选择模型，最终仍然以 test_paper.py 完整测试为准
                cur_score = cur_psnr + 0.5 * cur_dark_psnr

                if best_score is None or cur_score > best_score:
                    best_score = cur_score
                    torch.save(model.state_dict(), best_score_model_path)
                    print(
                        f"==> 已更新 best_score 模型: {best_score_model_path} "
                        f"(score={best_score:.4f})"
                    )

                if best_dark_psnr is None or cur_dark_psnr > best_dark_psnr:
                    best_dark_psnr = cur_dark_psnr
                    torch.save(model.state_dict(), best_dark_model_path)
                    print(
                        f"==> 已更新 best_dark 模型: {best_dark_model_path} "
                        f"(Dark PSNR={best_dark_psnr:.4f})"
                    )

            scheduler.step()

            writer.add_scalar("Loss/Total", avg_loss, epoch + 1)
            writer.add_scalar("Loss/L1", avg_l1_loss, epoch + 1)
            writer.add_scalar("Loss/VGG", avg_vgg_loss, epoch + 1)
            writer.add_scalar("Loss/SSIM", avg_ssim_loss, epoch + 1)
            writer.add_scalar("Loss/Dark", avg_dark_loss, epoch + 1)
            writer.add_scalar("Learning_Rate", current_lr, epoch + 1)

            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv_writer = csv.writer(f)
                csv_writer.writerow([
                    epoch + 1,
                    avg_loss,
                    avg_l1_loss,
                    avg_vgg_loss,
                    avg_ssim_loss,
                    avg_dark_loss,
                    "" if cur_psnr is None else cur_psnr,
                    "" if cur_ssim is None else cur_ssim,
                    "" if cur_dark_psnr is None else cur_dark_psnr,
                    "" if cur_dark_mae is None else cur_dark_mae,
                    "" if cur_dark_ratio is None else cur_dark_ratio,
                    current_lr,
                    "" if best_score is None else best_score,
                    "" if best_dark_psnr is None else best_dark_psnr
                ])

            latest_state = {
                "epoch": epoch + 1,
                "best_score": best_score,
                "best_dark_psnr": best_dark_psnr,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }

            save_checkpoint(latest_state, resume_path)
            torch.save(model.state_dict(), latest_model_path)

            if (epoch + 1) % SAVE_INTERVAL == 0:
                backup_path = os.path.join(
                    checkpoint_dir,
                    f"swinir_hdr_epoch_{epoch + 1}.pth"
                )
                torch.save(model.state_dict(), backup_path)
                print(f"==> 已保存阶段模型: {backup_path}")

            best_score_str = f"{best_score:.4f}" if best_score is not None else "N/A"
            best_dark_str = f"{best_dark_psnr:.4f}" if best_dark_psnr is not None else "N/A"

            print(
                f"[Epoch {epoch + 1}/{EPOCHS}] "
                f"Loss: {avg_loss:.6f}, "
                f"L1: {avg_l1_loss:.6f}, "
                f"VGG: {avg_vgg_loss:.6f}, "
                f"SSIM: {avg_ssim_loss:.6f}, "
                f"Dark: {avg_dark_loss:.6f}, "
                f"LR: {current_lr:.8f}, "
                f"Best Score: {best_score_str}, "
                f"Best Dark PSNR: {best_dark_str}"
            )

    except KeyboardInterrupt:
        print("\n[中断] 检测到手动停止。")

        if latest_state is not None:
            save_checkpoint(latest_state, resume_path)
            torch.save(model.state_dict(), latest_model_path)
            print(f"==> 最新进度已保存到: {resume_path}")
            print(f"==> 最新模型已保存到: {latest_model_path}")
        else:
            print("==> 当前尚无可保存的训练状态。")

    finally:
        writer.close()
        print("==> TensorBoard Writer 已关闭。")


if __name__ == "__main__":
    train()