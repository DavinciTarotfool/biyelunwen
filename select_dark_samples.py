# select_dark_samples.py
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r"F:\SDR2HDR_Research")

SDR_DIR = ROOT / "data" / "HDRTV" / "test_set" / "test_sdr"
HDR_DIR = ROOT / "data" / "HDRTV" / "test_set" / "test_hdr"

OUT_CSV = ROOT / "test_results_paper" / "selected_dark_samples.csv"

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def get_images(folder):
    imgs = []
    for ext in IMAGE_EXTS:
        imgs.extend(folder.rglob(f"*{ext}"))
        imgs.extend(folder.rglob(f"*{ext.upper()}"))
    return sorted(set(imgs))


def luma_from_image(path):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y


def main():
    hdr_imgs = get_images(HDR_DIR)
    sdr_imgs = get_images(SDR_DIR)

    sdr_map = {p.name: p for p in sdr_imgs}

    records = []

    for hdr_path in hdr_imgs:
        if hdr_path.name not in sdr_map:
            continue

        y = luma_from_image(hdr_path)

        dark_ratio = float(np.mean(y < 0.15))
        very_dark_ratio = float(np.mean(y < 0.08))
        bright_ratio = float(np.mean(y > 0.80))
        contrast = float(np.percentile(y, 95) - np.percentile(y, 5))
        mean_luma = float(np.mean(y))

        # 暗部场景评分：暗部多、有一定对比度的优先
        dark_score = dark_ratio * 10 + very_dark_ratio * 8 + contrast

        # 高对比场景评分：既有暗部又有亮部的优先
        high_contrast_score = dark_ratio * 5 + bright_ratio * 5 + contrast * 2

        records.append({
            "filename": hdr_path.name,
            "sdr_path": str(sdr_map[hdr_path.name]),
            "hdr_path": str(hdr_path),
            "dark_ratio": dark_ratio,
            "very_dark_ratio": very_dark_ratio,
            "bright_ratio": bright_ratio,
            "contrast": contrast,
            "mean_luma": mean_luma,
            "dark_score": dark_score,
            "high_contrast_score": high_contrast_score,
        })

    df = pd.DataFrame(records)

    if df.empty:
        print("没有找到 SDR 和 HDR 文件名匹配的样本。")
        return

    df = df.sort_values("dark_score", ascending=False)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] 已保存：{OUT_CSV}")
    print("\n暗部场景 Top 10：")
    print(df[["filename", "dark_ratio", "very_dark_ratio", "bright_ratio", "contrast", "dark_score"]].head(10))


if __name__ == "__main__":
    main()