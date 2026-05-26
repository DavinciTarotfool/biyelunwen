# make_visual_compare.py
# -*- coding: utf-8 -*-

import os
import re
import glob

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


from pathlib import Path

ROOT = Path(r"F:\SDR2HDR_Research")

BASELINE_DIR = ROOT / "results"
FINETUNE_DIR = ROOT / "results_finetune"
FINAL_DIR = ROOT / "results_dark_loss"

DATA_DIR = ROOT / "data" / "HDRTV"
TEST_SET_DIR = DATA_DIR / "test_set"

SDR_CANDIDATE_DIRS = [
    TEST_SET_DIR / "test_sdr",
]

GT_CANDIDATE_DIRS = [
    TEST_SET_DIR / "test_hdr",
]

OUT_DIR = ROOT / "test_results_paper" / "visual_compare"

# 指标文件。没有也没关系，脚本会改用图像亮度自动选图
BASELINE_METRICS_CSV = ROOT / "baseline_metrics.csv"
FINETUNE_METRICS_CSV = ROOT / "finetune_l1_vgg_ssim_metrics.csv"
FINAL_METRICS_CSV = ROOT / "dark_loss_best_score_metrics.csv"

# 论文图像尺寸设置
CELL_W = 300
CELL_H = 220
CROP_CELL_H = 150

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


# =========================
# 2. 工具函数
# =========================

def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def normalize_key(path: Path) -> str:
    """
    用于匹配同一张图。
    会去掉常见后缀，比如 _pred, _output, _baseline, _final 等。
    """
    stem = path.stem.lower()

    patterns = [
        r"_pred$", r"_prediction$", r"_output$", r"_out$",
        r"_baseline$", r"_base$", r"_finetune$", r"_final$",
        r"_dark$", r"_darkloss$", r"_dark_loss$",
        r"_sdr$", r"_hdr$", r"_gt$",
    ]

    changed = True
    while changed:
        old = stem
        for p in patterns:
            stem = re.sub(p, "", stem)
        changed = old != stem

    return stem


def index_images(root: Path) -> dict:
    """
    递归索引某个目录下的所有图片。
    返回：{归一化文件名: 图片路径}
    """
    if not root.exists():
        print(f"[WARN] 目录不存在：{root}")
        return {}

    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(root.rglob(f"*{ext}"))
        paths.extend(root.rglob(f"*{ext.upper()}"))

    result = {}
    for p in paths:
        if is_image_file(p):
            key = normalize_key(p)
            # 如果同名多个，优先保留路径较短的，通常更可能是最终输出图
            if key not in result or len(str(p)) < len(str(result[key])):
                result[key] = p

    return result


def find_first_existing_dir(candidates):
    for d in candidates:
        if d.exists():
            imgs = index_images(d)
            if len(imgs) > 0:
                return d
    return None


def find_sdr_and_gt_dirs():
    sdr_dir = find_first_existing_dir(SDR_CANDIDATE_DIRS)
    gt_dir = find_first_existing_dir(GT_CANDIDATE_DIRS)

    # 在 data 下递归猜测
    if sdr_dir is None:
        possible = []
        for d in DATA_DIR.rglob("*"):
            if d.is_dir() and ("sdr" in d.name.lower()) and ("test" in str(d).lower()):
                possible.append(d)
        sdr_dir = find_first_existing_dir(possible)

    if gt_dir is None:
        possible = []
        for d in DATA_DIR.rglob("*"):
            name = d.name.lower()
            if d.is_dir() and (("hdr" in name) or ("gt" in name)) and ("test" in str(d).lower()):
                possible.append(d)
        gt_dir = find_first_existing_dir(possible)

    return sdr_dir, gt_dir


def read_image(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img


def image_to_luma(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img).astype(np.float32) / 255.0
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y


def compute_luma_stats(path: Path) -> dict:
    img = read_image(path)
    y = image_to_luma(img)
    return {
        "dark_ratio_img": float(np.mean(y < 0.15)),
        "bright_ratio_img": float(np.mean(y > 0.80)),
        "contrast_img": float(np.percentile(y, 95) - np.percentile(y, 5)),
        "mean_luma_img": float(np.mean(y)),
    }


def load_metrics(csv_path: Path, prefix: str) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"[WARN] 指标文件不存在：{csv_path}")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)

    # 自动找文件名列
    name_col = None
    for c in df.columns:
        lc = c.lower()
        if lc in ["filename", "file", "image", "img", "name", "path"]:
            name_col = c
            break

    if name_col is None:
        # 兜底：找包含 file/name/path 的列
        for c in df.columns:
            lc = c.lower()
            if "file" in lc or "name" in lc or "path" in lc or "image" in lc:
                name_col = c
                break

    if name_col is None:
        print(f"[WARN] {csv_path.name} 找不到文件名列，跳过指标读取")
        return pd.DataFrame()

    df["key"] = df[name_col].apply(lambda x: normalize_key(Path(str(x))))

    keep_cols = ["key"]
    rename = {}

    for c in df.columns:
        lc = c.lower()
        if c == "key":
            continue

        if lc == "psnr" or "psnr" == lc:
            keep_cols.append(c)
            rename[c] = f"{prefix}_psnr"
        elif lc == "ssim" or "ssim" == lc:
            keep_cols.append(c)
            rename[c] = f"{prefix}_ssim"
        elif "dark" in lc and "psnr" in lc:
            keep_cols.append(c)
            rename[c] = f"{prefix}_dark_psnr"
        elif "dark" in lc and "mae" in lc:
            keep_cols.append(c)
            rename[c] = f"{prefix}_dark_mae"
        elif "dark" in lc and "ratio" in lc:
            keep_cols.append(c)
            rename[c] = f"{prefix}_dark_ratio"

    out = df[keep_cols].rename(columns=rename)

    # 去重
    out = out.drop_duplicates(subset=["key"], keep="first")
    return out


def find_darkest_crop_box(img: Image.Image, crop_ratio=0.35):
    """
    在 GT 图中找最暗的一块区域，用作局部放大区域。
    """
    w, h = img.size
    crop_w = max(32, int(w * crop_ratio))
    crop_h = max(32, int(h * crop_ratio))

    y = image_to_luma(img)

    best_score = 1e9
    best_box = (0, 0, crop_w, crop_h)

    steps_x = 8
    steps_y = 8

    for iy in range(steps_y):
        for ix in range(steps_x):
            x0 = int(ix * (w - crop_w) / max(1, steps_x - 1))
            y0 = int(iy * (h - crop_h) / max(1, steps_y - 1))
            x1 = x0 + crop_w
            y1 = y0 + crop_h

            patch = y[y0:y1, x0:x1]
            mean_luma = float(np.mean(patch))
            contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))

            # 优先暗，同时保留一定纹理/对比度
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


def fit_to_cell(img: Image.Image, cell_w: int, cell_h: int) -> Image.Image:
    img = ImageOps.contain(img, (cell_w, cell_h))
    canvas = Image.new("RGB", (cell_w, cell_h), "white")
    x = (cell_w - img.width) // 2
    y = (cell_h - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def get_font(size=24, bold=False):
    """
    尝试加载 Windows 常见字体，失败就用默认字体。
    """
    font_paths = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def make_comparison_figure(paths: dict, out_path: Path, title: str):
    """
    生成两行对比图：
    第一行：完整图
    第二行：暗部局部放大
    """
    labels = ["SDR Input", "Baseline", "L1+VGG+SSIM", "Final", "GT HDR"]

    imgs = {
        "SDR Input": read_image(paths["sdr"]),
        "Baseline": read_image(paths["baseline"]),
        "L1+VGG+SSIM": read_image(paths["finetune"]),
        "Final": read_image(paths["final"]),
        "GT HDR": read_image(paths["gt"]),
    }

    gt_img = imgs["GT HDR"]
    gt_box = find_darkest_crop_box(gt_img, crop_ratio=0.35)
    gt_size = gt_img.size

    header_h = 55
    title_h = 55
    gap = 10
    cols = len(labels)

    fig_w = cols * CELL_W
    fig_h = title_h + header_h + CELL_H + gap + CROP_CELL_H + 30

    canvas = Image.new("RGB", (fig_w, fig_h), "white")
    draw = ImageDraw.Draw(canvas)

    font_title = get_font(28, bold=True)
    font_header = get_font(22, bold=True)
    font_note = get_font(18, bold=False)

    # 总标题
    draw.text((20, 12), title, fill="black", font=font_title)

    # 列标题
    y_header = title_h
    for i, label in enumerate(labels):
        x = i * CELL_W
        draw.text((x + 15, y_header + 12), label, fill="black", font=font_header)

    # 第一行完整图
    y_full = title_h + header_h
    y_crop = y_full + CELL_H + gap

    for i, label in enumerate(labels):
        x = i * CELL_W
        img = imgs[label].copy()

        # 在完整图上画局部放大框
        box = scale_box(gt_box, gt_size, img.size)
        d = ImageDraw.Draw(img)
        d.rectangle(box, outline="red", width=max(2, img.width // 250))

        cell = fit_to_cell(img, CELL_W, CELL_H)
        canvas.paste(cell, (x, y_full))

    # 第二行局部放大
    for i, label in enumerate(labels):
        x = i * CELL_W
        img = imgs[label].copy()

        box = scale_box(gt_box, gt_size, img.size)
        crop = img.crop(box)
        crop_cell = fit_to_cell(crop, CELL_W, CROP_CELL_H)
        canvas.paste(crop_cell, (x, y_crop))

    # 左下角说明
    draw.text((15, fig_h - 25), "Second row: dark-region zoom-in", fill="black", font=font_note)

    canvas.save(out_path, quality=95)
    print(f"[OK] 保存：{out_path}")


# =========================
# 3. 主流程
# =========================

def main():
    safe_mkdir(OUT_DIR)

    print("========== 查找图像目录 ==========")
    sdr_dir, gt_dir = find_sdr_and_gt_dirs()

    if sdr_dir is None:
        raise FileNotFoundError("没有找到 SDR 测试图目录，请检查 data 目录。")
    if gt_dir is None:
        raise FileNotFoundError("没有找到 HDR/GT 测试图目录，请检查 data 目录。")

    print(f"SDR_DIR      = {sdr_dir}")
    print(f"GT_HDR_DIR   = {gt_dir}")
    print(f"BASELINE_DIR = {BASELINE_DIR}")
    print(f"FINETUNE_DIR = {FINETUNE_DIR}")
    print(f"FINAL_DIR    = {FINAL_DIR}")

    print("\n========== 索引图片 ==========")
    sdr_index = index_images(sdr_dir)
    gt_index = index_images(gt_dir)
    baseline_index = index_images(BASELINE_DIR)
    finetune_index = index_images(FINETUNE_DIR)
    final_index = index_images(FINAL_DIR)

    print(f"SDR 图片数量      : {len(sdr_index)}")
    print(f"GT HDR 图片数量   : {len(gt_index)}")
    print(f"Baseline 图片数量 : {len(baseline_index)}")
    print(f"Finetune 图片数量 : {len(finetune_index)}")
    print(f"Final 图片数量    : {len(final_index)}")

    common_keys = sorted(
        set(sdr_index.keys())
        & set(gt_index.keys())
        & set(baseline_index.keys())
        & set(finetune_index.keys())
        & set(final_index.keys())
    )

    if len(common_keys) == 0:
        print("\n[ERROR] 没有找到五个目录都能匹配上的同名图片。")
        print("请确认 SDR、GT、Baseline、Finetune、Final 的图片文件名是否一致。")
        return

    print(f"可用于拼接的共同样本数量：{len(common_keys)}")

    df = pd.DataFrame({"key": common_keys})
    df["sdr_path"] = df["key"].map(lambda k: str(sdr_index[k]))
    df["gt_path"] = df["key"].map(lambda k: str(gt_index[k]))
    df["baseline_path"] = df["key"].map(lambda k: str(baseline_index[k]))
    df["finetune_path"] = df["key"].map(lambda k: str(finetune_index[k]))
    df["final_path"] = df["key"].map(lambda k: str(final_index[k]))

    print("\n========== 读取指标 CSV ==========")
    m_base = load_metrics(BASELINE_METRICS_CSV, "baseline")
    m_fine = load_metrics(FINETUNE_METRICS_CSV, "finetune")
    m_final = load_metrics(FINAL_METRICS_CSV, "final")

    for m in [m_base, m_fine, m_final]:
        if not m.empty:
            df = df.merge(m, on="key", how="left")

    print("\n========== 计算图像亮度特征 ==========")
    stats = []
    for _, row in df.iterrows():
        st = compute_luma_stats(Path(row["gt_path"]))
        st["key"] = row["key"]
        stats.append(st)

    df_stats = pd.DataFrame(stats)
    df = df.merge(df_stats, on="key", how="left")

    # 如果 CSV 有 dark_ratio，优先用 final_dark_ratio；否则用图像统计的 dark_ratio_img
    if "final_dark_ratio" in df.columns:
        df["dark_ratio_use"] = df["final_dark_ratio"].fillna(df["dark_ratio_img"])
    elif "finetune_dark_ratio" in df.columns:
        df["dark_ratio_use"] = df["finetune_dark_ratio"].fillna(df["dark_ratio_img"])
    elif "baseline_dark_ratio" in df.columns:
        df["dark_ratio_use"] = df["baseline_dark_ratio"].fillna(df["dark_ratio_img"])
    else:
        df["dark_ratio_use"] = df["dark_ratio_img"]

    # Dark PSNR 提升
    if "final_dark_psnr" in df.columns and "finetune_dark_psnr" in df.columns:
        df["dark_psnr_gain"] = df["final_dark_psnr"] - df["finetune_dark_psnr"]
    elif "final_dark_psnr" in df.columns and "baseline_dark_psnr" in df.columns:
        df["dark_psnr_gain"] = df["final_dark_psnr"] - df["baseline_dark_psnr"]
    else:
        df["dark_psnr_gain"] = np.nan

    # 普通 PSNR 变化
    if "final_psnr" in df.columns and "finetune_psnr" in df.columns:
        df["psnr_gain"] = df["final_psnr"] - df["finetune_psnr"]
    elif "final_psnr" in df.columns and "baseline_psnr" in df.columns:
        df["psnr_gain"] = df["final_psnr"] - df["baseline_psnr"]
    else:
        df["psnr_gain"] = np.nan

    # =========================
    # 4. 自动选 3 张代表图
    # =========================

    # 暗部明显样本：暗部比例高 + Dark PSNR 提升大
    df["score_dark_scene"] = (
        df["dark_ratio_use"].fillna(0) * 10
        + df["dark_psnr_gain"].fillna(0)
        + df["contrast_img"].fillna(0)
    )

    # 高对比样本：既有暗部也有亮部，且对比度强
    df["score_high_contrast"] = (
        df["dark_ratio_img"].fillna(0) * 4
        + df["bright_ratio_img"].fillna(0) * 4
        + df["contrast_img"].fillna(0) * 2
    )

    # 普通稳定样本：亮度适中、最终 PSNR 不差、不要和前两张重复
    if "final_psnr" in df.columns:
        psnr_norm = df["final_psnr"].fillna(df["final_psnr"].median())
    else:
        psnr_norm = pd.Series(np.zeros(len(df)), index=df.index)

    df["score_normal"] = (
        -abs(df["mean_luma_img"].fillna(0.5) - 0.5)
        + 0.03 * psnr_norm
        - 0.5 * df["dark_ratio_img"].fillna(0)
    )

    used = set()

    dark_row = df.sort_values("score_dark_scene", ascending=False).iloc[0]
    used.add(dark_row["key"])

    high_df = df[~df["key"].isin(used)]
    high_row = high_df.sort_values("score_high_contrast", ascending=False).iloc[0]
    used.add(high_row["key"])

    normal_df = df[~df["key"].isin(used)]
    normal_row = normal_df.sort_values("score_normal", ascending=False).iloc[0]
    used.add(normal_row["key"])

    selected = pd.DataFrame([
        {"figure": "fig4_6_dark_scene_comparison.png", "type": "dark_scene", **dark_row.to_dict()},
        {"figure": "fig4_7_high_contrast_scene_comparison.png", "type": "high_contrast_scene", **high_row.to_dict()},
        {"figure": "fig4_8_normal_scene_comparison.png", "type": "normal_scene", **normal_row.to_dict()},
    ])

    selected_csv = OUT_DIR / "selected_samples.csv"
    selected.to_csv(selected_csv, index=False, encoding="utf-8-sig")
    print(f"\n[OK] 已保存自动选图结果：{selected_csv}")

    print("\n========== 选中的样本 ==========")
    for _, r in selected.iterrows():
        print(f"{r['type']}: {r['key']} -> {r['figure']}")

    # =========================
    # 5. 生成三张论文图
    # =========================

    def row_to_paths(row):
        return {
            "sdr": Path(row["sdr_path"]),
            "gt": Path(row["gt_path"]),
            "baseline": Path(row["baseline_path"]),
            "finetune": Path(row["finetune_path"]),
            "final": Path(row["final_path"]),
        }

    make_comparison_figure(
        row_to_paths(dark_row),
        OUT_DIR / "fig4_6_dark_scene_comparison.png",
        "Fig. 4.6 Visual comparison on a dark scene"
    )

    make_comparison_figure(
        row_to_paths(high_row),
        OUT_DIR / "fig4_7_high_contrast_scene_comparison.png",
        "Fig. 4.7 Visual comparison on a high-contrast scene"
    )

    make_comparison_figure(
        row_to_paths(normal_row),
        OUT_DIR / "fig4_8_normal_scene_comparison.png",
        "Fig. 4.8 Visual comparison on a normal scene"
    )

    print("\n全部完成。输出目录：")
    print(OUT_DIR)


if __name__ == "__main__":
    main()