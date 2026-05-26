# predict_selected_dark_and_compare.py
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path

import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================
# 1. 基本路径配置
# ============================================================

ROOT = Path(r"F:\SDR2HDR_Research")

SELECTED_CSV = ROOT / "test_results_paper" / "selected_dark_samples.csv"

OUT_DIR = ROOT / "test_results_paper" / "selected_dark_prediction_compare"

PRED_BASELINE_DIR = OUT_DIR / "pred_baseline"
PRED_FINETUNE_DIR = OUT_DIR / "pred_l1_vgg_ssim"
PRED_FINAL_DIR = OUT_DIR / "pred_final"
COMPARE_DIR = OUT_DIR / "comparison_figures"

# 选择暗部场景前几张图
TOP_N = 3

# ============================================================
# 2. 这里改成你自己的三个模型权重路径
# ============================================================

BASELINE_CKPT = ROOT / "checkpoints" / "swinir_hdr_best_baseline.pth"
FINETUNE_CKPT = ROOT / "checkpoints_finetune" / "swinir_hdr_best.pth"
FINAL_CKPT = ROOT / "checkpoints_dark_loss" / "swinir_hdr_best_score.pth"

# ============================================================
# 3. SwinIR 模型配置
# 必须和你训练时一致
# ============================================================

MODEL_KWARGS = dict(
    img_size=128,
    patch_size=1,
    in_chans=3,
    embed_dim=90,
    depths=[6, 6, 6, 6, 6, 6],
    num_heads=[6, 6, 6, 6, 6, 6],
    window_size=8,
    mlp_ratio=2.0,
    qkv_bias=True,
    qk_scale=None,
    drop_rate=0.0,
    attn_drop_rate=0.0,
    drop_path_rate=0.1,
    ape=False,
    patch_norm=True,
    use_checkpoint=False,
    upscale=1,
    img_range=1.0,
    upsampler="",
    resi_connection="1conv",
)


# ============================================================
# 4. 导入 SwinIR
# ============================================================

# ============================================================
# 4. 导入 SwinIR
# ============================================================

# ============================================================
# 4. 导入 SwinIR
# ============================================================

SWINIR_ROOT = ROOT / "SwinIR_main"
sys.path.insert(0, str(SWINIR_ROOT))

from models.network_swinir import SwinIR

print("[OK] 成功导入 SwinIR:", SWINIR_ROOT / "models" / "network_swinir.py")


# ============================================================
# 5. 图像读写与模型推理函数
# ============================================================

def mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def read_sdr_image(path: Path) -> torch.Tensor:
    """
    读取 SDR 输入图。
    默认按 8bit 图像处理，归一化到 [0,1]。
    返回 tensor: 1 x 3 x H x W
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32) / 255.0

    img = np.clip(img, 0.0, 1.0)
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    return tensor


def read_image_for_display(path: Path) -> Image.Image:
    """
    用于拼图展示。
    如果是 16bit HDR，会做简单归一化显示。
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
        # 为了论文展示，对 HDR 做简单 gamma 显示
        img = np.power(np.clip(img, 0, 1), 1 / 2.2)
        img = (img * 255.0).round().astype(np.uint8)
    else:
        img = img.astype(np.float32) / 255.0
        img = np.clip(img, 0, 1)
        img = (img * 255.0).round().astype(np.uint8)

    return Image.fromarray(img)


def save_prediction(tensor: torch.Tensor, path: Path):
    """
    保存模型预测结果为 8bit PNG，方便论文展示。
    tensor: 1 x 3 x H x W, range [0,1]
    """
    pred = tensor.squeeze(0).detach().cpu().float().clamp(0, 1)
    pred = pred.permute(1, 2, 0).numpy()
    pred = (pred * 255.0).round().astype(np.uint8)
    pred = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), pred)


def load_checkpoint_flexible(ckpt_path: Path):
    """
    兼容不同训练脚本保存的 checkpoint 格式。
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"权重文件不存在：{ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    if isinstance(ckpt, dict):
        for key in [
            "params",
            "params_ema",
            "state_dict",
            "model",
            "net",
            "network",
            "model_state_dict",
        ]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]

    if isinstance(ckpt, dict):
        return ckpt

    raise RuntimeError(f"无法识别 checkpoint 格式：{ckpt_path}")


def remove_module_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        new_state[k] = v
    return new_state


def build_model(ckpt_path: Path, device):
    model = SwinIR(**MODEL_KWARGS)
    state = load_checkpoint_flexible(ckpt_path)
    state = remove_module_prefix(state)

    missing, unexpected = model.load_state_dict(state, strict=False)

    if len(missing) > 0:
        print(f"\n[WARN] 加载 {ckpt_path.name} 时存在 missing keys，前20个：")
        print(missing[:20])

    if len(unexpected) > 0:
        print(f"\n[WARN] 加载 {ckpt_path.name} 时存在 unexpected keys，前20个：")
        print(unexpected[:20])

    model = model.to(device)
    model.eval()
    return model


def pad_to_window_size(x, window_size=8):
    """
    SwinIR 需要尺寸是 window_size 的倍数。
    """
    _, _, h, w = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size

    if pad_h != 0 or pad_w != 0:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

    return x, h, w


@torch.no_grad()
def predict_one(model, sdr_path: Path, device):
    """
    分块推理版本，避免大图整图输入导致显存不足。
    输入：SDR 图像路径
    输出：1 x 3 x H x W, range [0,1]
    """
    x = read_sdr_image(sdr_path).to(device)
    _, _, h, w = x.shape

    tile = 256       # 单块大小，显存不够就改成 128
    overlap = 16     # 重叠区域，减少拼接边缘痕迹
    window_size = MODEL_KWARGS["window_size"]

    output = torch.zeros_like(x)
    weight = torch.zeros_like(x)

    stride = tile - overlap

    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)

            # 保证最后一块尽量有 tile 大小
            y0_eff = max(0, y1 - tile)
            x0_eff = max(0, x1 - tile)
            y1_eff = y1
            x1_eff = x1

            patch = x[:, :, y0_eff:y1_eff, x0_eff:x1_eff]

            # pad 到 window_size 的倍数
            _, _, ph, pw = patch.shape
            pad_h = (window_size - ph % window_size) % window_size
            pad_w = (window_size - pw % window_size) % window_size

            if pad_h != 0 or pad_w != 0:
                patch_pad = torch.nn.functional.pad(
                    patch,
                    (0, pad_w, 0, pad_h),
                    mode="reflect"
                )
            else:
                patch_pad = patch

            pred = model(patch_pad)
            pred = pred[:, :, :ph, :pw].clamp(0, 1)

            output[:, :, y0_eff:y1_eff, x0_eff:x1_eff] += pred
            weight[:, :, y0_eff:y1_eff, x0_eff:x1_eff] += 1.0

    output = output / torch.clamp(weight, min=1.0)
    return output.clamp(0, 1)


# ============================================================
# 6. 拼接论文对比图
# ============================================================

CELL_W = 300
CELL_H = 220
CROP_CELL_H = 150


def get_font(size=24, bold=False):
    font_candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def fit_to_cell(img: Image.Image, cell_w: int, cell_h: int) -> Image.Image:
    img = ImageOps.contain(img, (cell_w, cell_h))
    canvas = Image.new("RGB", (cell_w, cell_h), "white")
    x = (cell_w - img.width) // 2
    y = (cell_h - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def image_luma(img: Image.Image):
    arr = np.asarray(img).astype(np.float32) / 255.0
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def find_dark_crop_box(img: Image.Image, crop_ratio=0.35):
    """
    自动找最暗且有一定细节的区域，用于第二行局部放大。
    """
    w, h = img.size
    crop_w = max(32, int(w * crop_ratio))
    crop_h = max(32, int(h * crop_ratio))

    y = image_luma(img)

    best_score = 1e9
    best_box = (0, 0, crop_w, crop_h)

    for iy in range(8):
        for ix in range(8):
            x0 = int(ix * (w - crop_w) / max(1, 7))
            y0 = int(iy * (h - crop_h) / max(1, 7))
            x1 = x0 + crop_w
            y1 = y0 + crop_h

            patch = y[y0:y1, x0:x1]
            mean_luma = float(np.mean(patch))
            contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))

            score = mean_luma - 0.15 * contrast

            if score < best_score:
                best_score = score
                best_box = (x0, y0, x1, y1)

    return best_box


def scale_box(box, src_size, dst_size):
    x0, y0, x1, y1 = box
    sw, sh = src_size
    dw, dh = dst_size

    sx = dw / sw
    sy = dh / sh

    return (
        int(x0 * sx),
        int(y0 * sy),
        int(x1 * sx),
        int(y1 * sy),
    )


def make_compare_figure(
    sdr_path: Path,
    baseline_path: Path,
    finetune_path: Path,
    final_path: Path,
    gt_path: Path,
    out_path: Path,
    title: str,
):
    labels = ["SDR Input", "Baseline", "L1+VGG+SSIM", "Final", "GT HDR"]

    imgs = {
        "SDR Input": read_image_for_display(sdr_path),
        "Baseline": read_image_for_display(baseline_path),
        "L1+VGG+SSIM": read_image_for_display(finetune_path),
        "Final": read_image_for_display(final_path),
        "GT HDR": read_image_for_display(gt_path),
    }

    gt_img = imgs["GT HDR"]
    gt_box = find_dark_crop_box(gt_img, crop_ratio=0.35)
    gt_size = gt_img.size

    title_h = 55
    header_h = 55
    gap = 10
    note_h = 35

    fig_w = CELL_W * len(labels)
    fig_h = title_h + header_h + CELL_H + gap + CROP_CELL_H + note_h

    canvas = Image.new("RGB", (fig_w, fig_h), "white")
    draw = ImageDraw.Draw(canvas)

    font_title = get_font(28, bold=True)
    font_header = get_font(22, bold=True)
    font_note = get_font(18, bold=False)

    draw.text((20, 12), title, fill="black", font=font_title)

    y_header = title_h
    y_full = title_h + header_h
    y_crop = y_full + CELL_H + gap

    for i, label in enumerate(labels):
        x = i * CELL_W
        draw.text((x + 15, y_header + 12), label, fill="black", font=font_header)

    # 第一行：完整图
    for i, label in enumerate(labels):
        img = imgs[label].copy()

        box = scale_box(gt_box, gt_size, img.size)
        d = ImageDraw.Draw(img)
        d.rectangle(box, outline="red", width=max(2, img.width // 250))

        cell = fit_to_cell(img, CELL_W, CELL_H)
        canvas.paste(cell, (i * CELL_W, y_full))

    # 第二行：暗部局部放大
    for i, label in enumerate(labels):
        img = imgs[label].copy()
        box = scale_box(gt_box, gt_size, img.size)
        crop = img.crop(box)

        cell = fit_to_cell(crop, CELL_W, CROP_CELL_H)
        canvas.paste(cell, (i * CELL_W, y_crop))

    draw.text(
        (15, fig_h - 28),
        "Second row: dark-region zoom-in",
        fill="black",
        font=font_note,
    )

    canvas.save(out_path, quality=95)
    print(f"[OK] 保存对比图：{out_path}")


# ============================================================
# 7. 主流程
# ============================================================

def main():
    mkdir(OUT_DIR)
    mkdir(PRED_BASELINE_DIR)
    mkdir(PRED_FINETUNE_DIR)
    mkdir(PRED_FINAL_DIR)
    mkdir(COMPARE_DIR)

    if not SELECTED_CSV.exists():
        raise FileNotFoundError(f"找不到暗部样本CSV：{SELECTED_CSV}")

    df = pd.read_csv(SELECTED_CSV)

    if "sdr_path" not in df.columns or "hdr_path" not in df.columns:
        raise RuntimeError("selected_dark_samples.csv 中必须包含 sdr_path 和 hdr_path 两列。")

    df = df.iloc[20:23].copy()
    df = df.reset_index(drop=True)

    # df = df.tail(TOP_N).copy()
    # df = df.reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    print("\n========== 加载模型 ==========")
    print(f"Baseline 权重 : {BASELINE_CKPT}")
    print(f"Finetune 权重 : {FINETUNE_CKPT}")
    print(f"Final 权重    : {FINAL_CKPT}")

    baseline_model = build_model(BASELINE_CKPT, device)
    finetune_model = build_model(FINETUNE_CKPT, device)
    final_model = build_model(FINAL_CKPT, device)

    records = []

    print("\n========== 开始预测并生成对比图 ==========")

    for idx, row in df.iterrows():
        filename = row["filename"] if "filename" in df.columns else Path(row["sdr_path"]).name

        sdr_path = Path(row["sdr_path"])
        gt_path = Path(row["hdr_path"])

        print(f"\n[{idx + 1}] 处理：{filename}")
        print(f"SDR: {sdr_path}")
        print(f"GT : {gt_path}")

        pred_baseline_path = PRED_BASELINE_DIR / filename
        pred_finetune_path = PRED_FINETUNE_DIR / filename
        pred_final_path = PRED_FINAL_DIR / filename

        y_base = predict_one(baseline_model, sdr_path, device)
        save_prediction(y_base, pred_baseline_path)

        y_fine = predict_one(finetune_model, sdr_path, device)
        save_prediction(y_fine, pred_finetune_path)

        y_final = predict_one(final_model, sdr_path, device)
        save_prediction(y_final, pred_final_path)

        compare_path = COMPARE_DIR / f"fig4_dark_visual_compare_{idx + 1}_{Path(filename).stem}.png"

        make_compare_figure(
            sdr_path=sdr_path,
            baseline_path=pred_baseline_path,
            finetune_path=pred_finetune_path,
            final_path=pred_final_path,
            gt_path=gt_path,
            out_path=compare_path,
            title=f"Dark scene visual comparison: {filename}",
        )

        records.append({
            "filename": filename,
            "sdr_path": str(sdr_path),
            "gt_path": str(gt_path),
            "pred_baseline": str(pred_baseline_path),
            "pred_l1_vgg_ssim": str(pred_finetune_path),
            "pred_final": str(pred_final_path),
            "comparison_figure": str(compare_path),
        })

    record_csv = OUT_DIR / "prediction_compare_records.csv"
    pd.DataFrame(records).to_csv(record_csv, index=False, encoding="utf-8-sig")

    print("\n========== 完成 ==========")
    print(f"预测结果目录：{OUT_DIR}")
    print(f"对比图目录：{COMPARE_DIR}")
    print(f"记录文件：{record_csv}")


if __name__ == "__main__":
    main()