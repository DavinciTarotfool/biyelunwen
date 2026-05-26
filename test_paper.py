import os
import csv
import argparse
import cv2
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

from dataset_hdr import HDRDataset
from SwinIR_main.models.network_swinir import SwinIR


# ============================================================
# 1. 基础工具函数
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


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


def to_uint16_rgb(x):
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    return (x * 65535.0).round().astype(np.uint16)


def rgb_to_bgr(img):
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


# ============================================================
# 2. 分块推理
# ============================================================

def forward_chop(model, x, shave=4, min_size=256 * 256, use_amp=True):
    """
    分块推理，防止大图 OOM。

    min_size 越大，切块越少，速度可能越快，但显存占用越高。
    推荐先用：
    256*256 = 65536
    如果显存够，再试：
    512*512 = 262144
    """
    b, c, h, w = x.size()
    assert b == 1, "forward_chop 只支持 batch_size=1"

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


def predict_image(
    model,
    sdr,
    use_amp=True,
    shave=4,
    min_size=256 * 256,
    force_chop=True
):
    """
    force_chop=True:
        直接分块推理，不先尝试整图推理。
        适合显存不足或整图尝试很慢的情况。

    force_chop=False:
        先尝试整图推理，OOM 后再分块。
    """
    device = sdr.device

    if force_chop:
        pred = forward_chop(
            model=model,
            x=sdr,
            shave=shave,
            min_size=min_size,
            use_amp=use_amp
        )
        return pred, "chop"

    try:
        with autocast(device_type=device.type, enabled=use_amp):
            pred = model(sdr)

        return pred, "full"

    except torch.OutOfMemoryError:
        print("[警告] 整图推理 OOM，切换为分块推理。")

        if device.type == "cuda":
            torch.cuda.empty_cache()

        pred = forward_chop(
            model=model,
            x=sdr,
            shave=shave,
            min_size=min_size,
            use_amp=use_amp
        )

        return pred, "chop"


# ============================================================
# 3. CSV 断点续测
# ============================================================

def write_header_if_needed(csv_path):
    need_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0

    if need_header:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "index",
                "name",
                "psnr",
                "ssim",
                "dark_psnr",
                "dark_mae",
                "dark_ratio",
                "infer_mode"
            ])


def load_done_names(csv_path):
    done = set()

    if not os.path.exists(csv_path):
        return done

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            return done

        if "name" not in reader.fieldnames:
            return done

        for row in reader:
            name = row.get("name", "").strip()
            if name:
                done.add(name)

    return done


def summarize_csv(csv_path, summary_path):
    psnr_list = []
    ssim_list = []
    dark_psnr_list = []
    dark_mae_list = []
    dark_ratio_list = []

    if not os.path.exists(csv_path):
        print("[警告] metrics.csv 不存在，无法汇总。")
        return

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                psnr_list.append(float(row["psnr"]))
                ssim_list.append(float(row["ssim"]))

                dark_psnr_text = row.get("dark_psnr", "")
                dark_mae_text = row.get("dark_mae", "")
                dark_ratio_text = row.get("dark_ratio", "")

                if dark_psnr_text not in ["", "nan", "NaN"]:
                    dark_psnr_list.append(float(dark_psnr_text))

                if dark_mae_text not in ["", "nan", "NaN"]:
                    dark_mae_list.append(float(dark_mae_text))

                if dark_ratio_text not in ["", "nan", "NaN"]:
                    dark_ratio_list.append(float(dark_ratio_text))

            except Exception:
                continue

    def mean_or_nan(values):
        if len(values) == 0:
            return np.nan
        return float(np.mean(values))

    summary = {
        "num_images": len(psnr_list),
        "mean_psnr": mean_or_nan(psnr_list),
        "mean_ssim": mean_or_nan(ssim_list),
        "mean_dark_psnr": mean_or_nan(dark_psnr_list),
        "mean_dark_mae": mean_or_nan(dark_mae_list),
        "mean_dark_ratio": mean_or_nan(dark_ratio_list),
    }

    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])

    print("\n========== 当前测试汇总 ==========")
    print(f"测试图片数: {summary['num_images']}")

    if not np.isnan(summary["mean_psnr"]):
        print(f"Mean PSNR: {summary['mean_psnr']:.4f} dB")

    if not np.isnan(summary["mean_ssim"]):
        print(f"Mean SSIM: {summary['mean_ssim']:.6f}")

    if not np.isnan(summary["mean_dark_psnr"]):
        print(f"Mean Dark PSNR: {summary['mean_dark_psnr']:.4f} dB")

    if not np.isnan(summary["mean_dark_mae"]):
        print(f"Mean Dark MAE: {summary['mean_dark_mae']:.6f}")

    if not np.isnan(summary["mean_dark_ratio"]):
        print(f"Mean Dark Ratio: {summary['mean_dark_ratio']:.6f}")

    print(f"summary.csv 已保存到: {summary_path}")


# ============================================================
# 4. 模型加载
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


def load_model_weight(model, weight_path, device):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"找不到模型权重: {weight_path}")

    state = torch.load(weight_path, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state, strict=True)
    model.eval()

    print(f"==> 已加载模型权重: {weight_path}")


# ============================================================
# 5. 可选低光增强
# ============================================================

def build_lowlight_enhancer(args, device):
    if not args.use_lowlight_enhance:
        return None

    try:
        from lowlight_mask_enhance import MaskedCurveEnhancer
    except ImportError as e:
        raise ImportError(f"启用低光增强失败: {e}")

    enhancer = MaskedCurveEnhancer(
        strength=args.lowlight_strength,
        iterations=args.lowlight_iterations,
        dark_threshold=args.lowlight_dark_threshold,
        softness=args.lowlight_softness
    ).to(device)

    enhancer.eval()

    print("==> 已启用低光增强前处理")
    print(f"strength={args.lowlight_strength}")
    print(f"iterations={args.lowlight_iterations}")
    print(f"dark_threshold={args.lowlight_dark_threshold}")
    print(f"softness={args.lowlight_softness}")

    return enhancer


# ============================================================
# 6. 保存可视化图，可选
# ============================================================

def save_visual_results(
    save_dir,
    index,
    name,
    sdr_raw,
    pred_raw,
    gt_raw,
    pred_t,
    gt_t,
    enhanced_sdr_raw=None,
    save_pred16=False
):
    image_dir = os.path.join(save_dir, "images")
    ensure_dir(image_dir)

    stem = safe_name(name)
    prefix = f"{index:04d}_{stem}"

    save_sdr = to_uint8_rgb(sdr_raw)
    save_pred = to_uint8_rgb(pred_t)
    save_gt = to_uint8_rgb(gt_t)

    save_sdr_bgr = rgb_to_bgr(save_sdr)
    save_pred_bgr = rgb_to_bgr(save_pred)
    save_gt_bgr = rgb_to_bgr(save_gt)

    cv2.imwrite(os.path.join(image_dir, f"{prefix}_sdr.png"), save_sdr_bgr)
    cv2.imwrite(os.path.join(image_dir, f"{prefix}_pred.png"), save_pred_bgr)
    cv2.imwrite(os.path.join(image_dir, f"{prefix}_gt.png"), save_gt_bgr)

    if save_pred16:
        pred_16 = to_uint16_rgb(pred_raw)
        pred_16_bgr = rgb_to_bgr(pred_16)
        cv2.imwrite(os.path.join(image_dir, f"{prefix}_pred16.png"), pred_16_bgr)

    if enhanced_sdr_raw is not None:
        save_enhanced = to_uint8_rgb(enhanced_sdr_raw)
        save_enhanced_bgr = rgb_to_bgr(save_enhanced)
        cv2.imwrite(os.path.join(image_dir, f"{prefix}_enhanced_sdr.png"), save_enhanced_bgr)

        compare = np.hstack([
            save_sdr_bgr,
            save_enhanced_bgr,
            save_pred_bgr,
            save_gt_bgr
        ])
    else:
        compare = np.hstack([
            save_sdr_bgr,
            save_pred_bgr,
            save_gt_bgr
        ])

    cv2.imwrite(os.path.join(image_dir, f"{prefix}_compare.png"), compare)


# ============================================================
# 7. 主测试流程
# ============================================================

def run_test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("========== Paper Test ==========")
    print(f"实验名称: {args.exp_name}")
    print(f"设备: {device}")
    print(f"权重路径: {args.weight_path}")
    print(f"保存目录: {args.save_dir}")
    print(f"本次最大测试数量: {args.max_images}")
    print(f"跳过已完成: {args.skip_done}")
    print(f"AMP: {args.use_amp}")
    print(f"强制分块: {args.force_chop}")
    print(f"min_size: {args.min_size}")
    print(f"shave: {args.shave}")
    print(f"保存图片: {args.save_images}")
    print(f"保存图片间隔: {args.save_image_every}")
    print(f"保存 pred16: {args.save_pred16}")

    ensure_dir(args.save_dir)

    metrics_csv = os.path.join(args.save_dir, "metrics.csv")
    summary_csv = os.path.join(args.save_dir, "summary.csv")

    write_header_if_needed(metrics_csv)

    done_names = load_done_names(metrics_csv) if args.skip_done else set()

    test_sdr_path = os.path.join(args.base_data_path, "test_set", "test_sdr")
    test_hdr_path = os.path.join(args.base_data_path, "test_set", "test_hdr")

    if not os.path.exists(test_sdr_path):
        raise FileNotFoundError(f"测试集 SDR 路径不存在: {test_sdr_path}")

    if not os.path.exists(test_hdr_path):
        raise FileNotFoundError(f"测试集 HDR 路径不存在: {test_hdr_path}")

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
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    print(f"==> 测试集总数量: {len(test_set)}")
    print(f"==> 已完成数量: {len(done_names)}")

    model = build_swinir(
        patch_size=args.patch_size,
        device=device
    )

    load_model_weight(
        model=model,
        weight_path=args.weight_path,
        device=device
    )

    enhancer = build_lowlight_enhancer(args, device)

    processed_this_run = 0

    with open(metrics_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)

        with torch.inference_mode():
            for i, data in enumerate(tqdm(test_loader, desc=f"Testing {args.exp_name}")):
                name = data["name"][0] if "name" in data else f"sample_{i}.png"

                if args.skip_done and name in done_names:
                    continue

                if args.max_images is not None and processed_this_run >= args.max_images:
                    print(f"\n==> 本次达到 max_images={args.max_images}，停止。下次运行会自动继续。")
                    break

                sdr = data["SDR"].to(device, non_blocking=True)
                hdr = data["HDR"].to(device, non_blocking=True)

                enhanced_sdr_raw = None

                if enhancer is not None:
                    with torch.inference_mode():
                        sdr_input, _ = enhancer(sdr)

                    enhanced_sdr_raw = sdr_input[0].detach().cpu().numpy().transpose(1, 2, 0)
                else:
                    sdr_input = sdr

                pred, infer_mode = predict_image(
                    model=model,
                    sdr=sdr_input,
                    use_amp=args.use_amp,
                    shave=args.shave,
                    min_size=args.min_size,
                    force_chop=args.force_chop
                )

                pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)

                pred_raw = pred[0].detach().cpu().numpy().transpose(1, 2, 0)
                gt_raw = hdr[0].detach().cpu().numpy().transpose(1, 2, 0)
                sdr_raw = sdr[0].detach().cpu().numpy().transpose(1, 2, 0)

                pred_t = tone_map_np(pred_raw, args.mu)
                gt_t = tone_map_np(gt_raw, args.mu)

                psnr_val = psnr_func(gt_t, pred_t, data_range=1.0)
                ssim_val = ssim_func(gt_t, pred_t, data_range=1.0, channel_axis=2)

                dark_psnr, dark_ratio = calc_dark_psnr(
                    gt_t=gt_t,
                    pred_t=pred_t,
                    dark_threshold=args.dark_threshold
                )

                dark_mae = calc_dark_mae(
                    gt_t=gt_t,
                    pred_t=pred_t,
                    dark_threshold=args.dark_threshold
                )

                writer.writerow([
                    i,
                    name,
                    f"{psnr_val:.6f}",
                    f"{ssim_val:.6f}",
                    "" if np.isnan(dark_psnr) else f"{dark_psnr:.6f}",
                    "" if np.isnan(dark_mae) else f"{dark_mae:.6f}",
                    f"{dark_ratio:.6f}",
                    infer_mode
                ])
                f.flush()

                if args.save_images and (i % args.save_image_every == 0):
                    save_visual_results(
                        save_dir=args.save_dir,
                        index=i,
                        name=name,
                        sdr_raw=sdr_raw,
                        pred_raw=pred_raw,
                        gt_raw=gt_raw,
                        pred_t=pred_t,
                        gt_t=gt_t,
                        enhanced_sdr_raw=enhanced_sdr_raw,
                        save_pred16=args.save_pred16
                    )

                done_names.add(name)
                processed_this_run += 1

    summarize_csv(metrics_csv, summary_csv)

    print("\n========== 本次运行结束 ==========")
    print(f"本次新测试图片数: {processed_this_run}")
    print(f"metrics.csv: {metrics_csv}")
    print(f"summary.csv: {summary_csv}")


# ============================================================
# 8. 命令行参数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp_name",
        type=str,
        required=True,
        help="实验名称，例如 baseline / finetune_l1_vgg_ssim / final_dark"
    )

    parser.add_argument(
        "--base_data_path",
        type=str,
        default=r"F:\SDR2HDR_Research\data\HDRTV",
        help="HDRTV 数据集根目录"
    )

    parser.add_argument(
        "--weight_path",
        type=str,
        required=True,
        help="模型权重路径"
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="测试结果保存目录"
    )

    parser.add_argument(
        "--patch_size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--mu",
        type=float,
        default=5000.0
    )

    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="本次最多测试多少张。默认 None 表示尽量测完"
    )

    parser.add_argument(
        "--skip_done",
        action="store_true",
        help="跳过 metrics.csv 中已经完成的样本"
    )

    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="开启 AMP 推理"
    )

    parser.add_argument(
        "--force_chop",
        action="store_true",
        help="强制分块推理，不先尝试整图推理"
    )

    parser.add_argument(
        "--shave",
        type=int,
        default=4,
        help="分块重叠边缘大小"
    )

    parser.add_argument(
        "--min_size",
        type=int,
        default=256 * 256,
        help="分块最小面积，默认 256*256=65536"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--dark_threshold",
        type=float,
        default=0.15,
        help="暗部区域阈值"
    )

    parser.add_argument(
        "--save_images",
        action="store_true",
        help="是否保存可视化图片。默认不保存"
    )

    parser.add_argument(
        "--save_image_every",
        type=int,
        default=999999,
        help="每隔多少张保存一次可视化图片"
    )

    parser.add_argument(
        "--save_pred16",
        action="store_true",
        help="是否保存 16bit pred 图。默认不保存"
    )

    parser.add_argument(
        "--use_lowlight_enhance",
        action="store_true",
        help="是否启用低光增强前处理。论文主线实验默认不要开"
    )

    parser.add_argument("--lowlight_strength", type=float, default=0.6)
    parser.add_argument("--lowlight_iterations", type=int, default=4)
    parser.add_argument("--lowlight_dark_threshold", type=float, default=0.18)
    parser.add_argument("--lowlight_softness", type=float, default=0.08)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_test(args)