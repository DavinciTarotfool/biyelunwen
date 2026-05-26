import os
import cv2
import csv
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

from dataset_hdr import HDRDataset
from SwinIR_main.models.network_swinir import SwinIR

from lowlight_mask_enhance import MaskedCurveEnhancer  # 导入低光增强模块


def forward_chop(model, x, shave=16, min_size=96 * 96, use_amp=True):
    b, c, h, w = x.size()
    assert b == 1

    if h * w <= min_size:
        with autocast(device_type=x.device.type, enabled=use_amp):
            return model(x)

    h_half, w_half = h // 2, w // 2
    h_size, w_size = h_half + shave, w_half + shave

    x_chops = [
        x[:, :, 0:h_size, 0:w_size],
        x[:, :, 0:h_size, w - w_size:w],
        x[:, :, h - h_size:h, 0:w_size],
        x[:, :, h - h_size:h, w - w_size:w],
    ]

    y_chops = []
    for patch in x_chops:
        _, _, ph, pw = patch.size()
        if ph * pw <= min_size:
            with autocast(device_type=x.device.type, enabled=use_amp):
                y = model(patch)
        else:
            y = forward_chop(model, patch, shave=shave, min_size=min_size, use_amp=use_amp)
        y_chops.append(y)

    output = x.new_zeros((b, y_chops[0].size(1), h, w))

    output[:, :, 0:h_half, 0:w_half] = y_chops[0][:, :, 0:h_half, 0:w_half]
    output[:, :, 0:h_half, w_half:w] = y_chops[1][:, :, 0:h_half, w_size - (w - w_half):w_size]
    output[:, :, h_half:h, 0:w_half] = y_chops[2][:, :, h_size - (h - h_half):h_size, 0:w_half]
    output[:, :, h_half:h, w_half:w] = y_chops[3][:, :, h_size - (h - h_half):h_size, w_size - (w - w_half):w_size]

    return output


def tone_map_np(x, mu=5000):
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    return np.log1p(mu * x) / np.log1p(mu)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    PATCH_SIZE = 128
    MU = 5000
    use_amp = True

    MAX_TEST_IMAGES = 20  # 先最多测20张；测全量就改成 None
    SKIP_EXISTING = True  # 已经生成过结果图的样本直接跳过

    base_data_path = r"F:\SDR2HDR_Research\data\HDRTV"
    test_sdr_path = os.path.join(base_data_path, r"test_set\test_sdr")
    test_hdr_path = os.path.join(base_data_path, r"test_set\test_hdr")

    # weight_path = r"checkpoints\swinir_hdr_best.pth"
    # save_dir = r"test_results_baseline"
    #微调后测试
    # weight_path = r"checkpoints_finetune\swinir_hdr_best.pth"
    # save_dir = r"test_results_finetune_l1_vgg_ssim"
    weight_path = r"checkpoints_finetune\swinir_hdr_best.pth"
    save_dir = r"test_results_lowlight_enhance"
    os.makedirs(save_dir, exist_ok=True)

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
        upsampler="",
        resi_connection="1conv"
    ).to(device)

    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    enhancer = MaskedCurveEnhancer(
        strength=0.6,
        iterations=4,
        dark_threshold=0.18,
        softness=0.08
    ).to(device)

    enhancer.eval()

    test_set = HDRDataset(
        sdr_dir=test_sdr_path,
        hdr_dir=test_hdr_path,
        patch_size=None,
        is_train=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    psnr_list = []
    ssim_list = []

    csv_path = os.path.join(save_dir, "test_metrics.csv")

    # 如果 CSV 不存在或为空，就写表头
    need_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if need_header:
            writer.writerow(["index", "name", "psnr", "ssim"])

        with torch.inference_mode():
            processed_count = 0

            for i, data in enumerate(tqdm(test_loader, desc="Full Test")):
                if MAX_TEST_IMAGES is not None and processed_count >= MAX_TEST_IMAGES:
                    break

                name = data["name"][0] if "name" in data else f"sample_{i}.png"
                stem = os.path.splitext(name)[0]

                compare_path = os.path.join(save_dir, f"{i:03d}_{stem}_compare.png")
                pred16_path = os.path.join(save_dir, f"{i:03d}_{stem}_pred16.png")

                if SKIP_EXISTING and os.path.exists(compare_path) and os.path.exists(pred16_path):
                    print(f"[跳过] 已存在: {name}")
                    continue

                processed_count += 1
                sdr = data["SDR"].to(device)
                hdr = data["HDR"].to(device)

                with torch.no_grad():
                    sdr_input, dark_mask = enhancer(sdr)

                pred = forward_chop(
                    model,
                    sdr_input,
                    shave=8,
                    min_size=64 * 64,
                    use_amp=use_amp
                )

                pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)

                pred_raw = pred[0].cpu().numpy().transpose(1, 2, 0)
                gt_raw = hdr[0].cpu().numpy().transpose(1, 2, 0)
                sdr_raw = sdr[0].cpu().numpy().transpose(1, 2, 0)
                sdr_input_raw = sdr_input[0].detach().cpu().numpy().transpose(1, 2, 0)

                pred_t = tone_map_np(pred_raw, MU)
                gt_t = tone_map_np(gt_raw, MU)

                psnr_val = psnr_func(gt_t, pred_t, data_range=1.0)
                ssim_val = ssim_func(gt_t, pred_t, data_range=1.0, channel_axis=2)

                psnr_list.append(psnr_val)
                ssim_list.append(ssim_val)

                writer.writerow([i, name, psnr_val, ssim_val])
                f.flush()

                save_sdr = (np.clip(sdr_raw, 0, 1) * 255).round().astype(np.uint8)
                save_pred = (np.clip(pred_t, 0, 1) * 255).round().astype(np.uint8)
                save_gt = (np.clip(gt_t, 0, 1) * 255).round().astype(np.uint8)

                save_sdr = cv2.cvtColor(save_sdr, cv2.COLOR_RGB2BGR)
                save_pred = cv2.cvtColor(save_pred, cv2.COLOR_RGB2BGR)
                save_gt = cv2.cvtColor(save_gt, cv2.COLOR_RGB2BGR)

                save_sdr_input = (np.clip(sdr_input_raw, 0, 1) * 255).round().astype(np.uint8)
                save_sdr_input = cv2.cvtColor(save_sdr_input, cv2.COLOR_RGB2BGR)

                comparison = np.hstack([
                    save_sdr,
                    save_sdr_input,
                    save_pred,
                    save_gt
                ])
                cv2.imwrite(os.path.join(save_dir, f"{i:03d}_{stem}_compare.png"), comparison)

                pred_16 = (np.clip(pred_raw, 0, 1) * 65535).round().astype(np.uint16)
                pred_16 = cv2.cvtColor(pred_16, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(save_dir, f"{i:03d}_{stem}_pred16.png"), pred_16)

                if device.type == "cuda":
                    torch.cuda.empty_cache()

    mean_psnr = float(np.mean(psnr_list))
    mean_ssim = float(np.mean(ssim_list))

    print("\n========== Full Test Result ==========")
    print(f"Mean PSNR: {mean_psnr:.4f} dB")
    print(f"Mean SSIM: {mean_ssim:.6f}")
    print(f"Results saved to: {save_dir}")


if __name__ == "__main__":
    main()