import torch
import cv2
import numpy as np

print("--- 实验室环境检测报告 ---")
# 检测 GPU
if torch.cuda.is_available():
    print(f"【成功】检测到显卡: {torch.cuda.get_device_name(0)}")
    print(f"【成功】显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MB")
else:
    print("【失败】未检测到显卡，请检查驱动或 PyTorch 安装。")

# 检测 OpenCV
print(f"【成功】OpenCV 版本: {cv2.__version__}")
print("--------------------------")


sdr_path = r"F:\SDR2HDR_Research\data\HDRTV\training_set\train_sdr\black_006.png"
hdr_path = r"F:\SDR2HDR_Research\data\HDRTV\training_set\train_hdr\black_006.png"

# 读取图片，注意使用 IMREAD_UNCHANGED 以保持位深
img_sdr = cv2.imread(sdr_path, cv2.IMREAD_UNCHANGED)
img_hdr = cv2.imread(hdr_path, cv2.IMREAD_UNCHANGED)

print(f"SDR 图片最大像素值: {np.max(img_sdr)}") # 应该是 255 左右
print(f"HDR 图片最大像素值: {np.max(img_hdr)}") # 应该是 65535 左右 (如果是 16-bit)