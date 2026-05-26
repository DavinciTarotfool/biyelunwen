import os
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path

# --- 配置参数 ---
# 输入路径
SDR_DIR = r'F:\SDR2HDR_Research\data\HDRTV\training_set\train_sdr'
HDR_DIR = r'F:\SDR2HDR_Research\data\HDRTV\training_set\train_hdr'

# 输出路径 (我们会创建一个新的文件夹存放切块)
SAVE_DIR = r'F:\SDR2HDR_Research\data\HDRTV_Patches'
PATCH_SIZE = 480  # 切块大小
STRIDE = 240  # 步长 (步长小于切块大小意味着会有重叠，增加数据量)


def extract_patches():
    # 创建输出目录
    save_sdr = Path(SAVE_DIR) / 'train_sdr'
    save_hdr = Path(SAVE_DIR) / 'train_hdr'
    save_sdr.mkdir(parents=True, exist_ok=True)
    save_hdr.mkdir(parents=True, exist_ok=True)

    # 获取所有 SDR 文件名
    file_list = [f for f in os.listdir(SDR_DIR) if f.endswith('.png')]
    print(f"找到 {len(file_list)} 张原始图像，开始切块...")

    for file_name in tqdm(file_list):
        # 同步读取 SDR 和 HDR
        # 注意：HDR 必须使用 IMREAD_UNCHANGED 保持 16-bit 精度
        img_sdr = cv2.imread(os.path.join(SDR_DIR, file_name), cv2.IMREAD_UNCHANGED)
        img_hdr = cv2.imread(os.path.join(HDR_DIR, file_name), cv2.IMREAD_UNCHANGED)

        if img_sdr is None or img_hdr is None:
            continue

        h, w, _ = img_sdr.shape

        # 滑动窗口切块
        count = 0
        for i in range(0, h - PATCH_SIZE + 1, STRIDE):
            for j in range(0, w - PATCH_SIZE + 1, STRIDE):
                # 裁剪
                patch_sdr = img_sdr[i:i + PATCH_SIZE, j:j + PATCH_SIZE, :]
                patch_hdr = img_hdr[i:i + PATCH_SIZE, j:j + PATCH_SIZE, :]

                # 过滤掉全黑或信息量极低的块 (可选)
                if np.mean(patch_sdr) < 2:
                    continue

                # 保存切块
                patch_name = f"{Path(file_name).stem}_{count:03d}.png"
                cv2.imwrite(str(save_sdr / patch_name), patch_sdr)
                cv2.imwrite(str(save_hdr / patch_name), patch_hdr)
                count += 1

    print(f"切块完成！数据已保存至: {SAVE_DIR}")


if __name__ == "__main__":
    extract_patches()