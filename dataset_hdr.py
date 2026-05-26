import os
import cv2
import torch
import random
import numpy as np
from torch.utils.data import Dataset


class HDRDataset(Dataset):
    def __init__(self, sdr_dir, hdr_dir, patch_size=256, is_train=True):
        self.sdr_dir = sdr_dir
        self.hdr_dir = hdr_dir
        self.patch_size = patch_size
        self.is_train = is_train

        self.file_list = sorted([
            f for f in os.listdir(sdr_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
        ])

        if len(self.file_list) == 0:
            raise RuntimeError(f"在 {sdr_dir} 中没有找到图像文件。")

        missing_files = []
        for f in self.file_list:
            hdr_path = os.path.join(hdr_dir, f)
            if not os.path.exists(hdr_path):
                missing_files.append(f)

        if missing_files:
            raise FileNotFoundError(
                f"HDR 文件夹中缺少 {len(missing_files)} 个对应文件，例如: {missing_files[:5]}"
            )

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        file_name = self.file_list[index]

        sdr_path = os.path.join(self.sdr_dir, file_name)
        hdr_path = os.path.join(self.hdr_dir, file_name)

        img_sdr = cv2.imread(sdr_path, cv2.IMREAD_UNCHANGED)
        img_hdr = cv2.imread(hdr_path, cv2.IMREAD_UNCHANGED)

        if img_sdr is None:
            raise RuntimeError(f"读取 SDR 图像失败: {sdr_path}")
        if img_hdr is None:
            raise RuntimeError(f"读取 HDR 图像失败: {hdr_path}")

        # OpenCV 默认 BGR，这里转 RGB
        if img_sdr.ndim == 3:
            img_sdr = cv2.cvtColor(img_sdr, cv2.COLOR_BGR2RGB)
        if img_hdr.ndim == 3:
            img_hdr = cv2.cvtColor(img_hdr, cv2.COLOR_BGR2RGB)

        # 灰度图兜底到 3 通道
        if img_sdr.ndim == 2:
            img_sdr = np.expand_dims(img_sdr, axis=-1)
            img_sdr = np.repeat(img_sdr, 3, axis=-1)

        if img_hdr.ndim == 2:
            img_hdr = np.expand_dims(img_hdr, axis=-1)
            img_hdr = np.repeat(img_hdr, 3, axis=-1)

        img_sdr = img_sdr.astype(np.float32)
        img_hdr = img_hdr.astype(np.float32)

        # SDR 默认按 8-bit 归一化
        if img_sdr.max() > 1.0:
            img_sdr = img_sdr / 255.0

        # HDR 默认按 16-bit 归一化
        if img_hdr.max() > 1.0:
            img_hdr = img_hdr / 65535.0

        h, w, _ = img_sdr.shape
        h_hdr, w_hdr, _ = img_hdr.shape

        if h != h_hdr or w != w_hdr:
            raise ValueError(
                f"SDR/HDR 尺寸不一致: {file_name}, "
                f"SDR={img_sdr.shape}, HDR={img_hdr.shape}"
            )

        # --- 训练模式：随机裁剪 + 数据增强 ---
        if self.is_train:
            if self.patch_size is None:
                raise ValueError("训练模式下 patch_size 不能为 None。")

            if h < self.patch_size or w < self.patch_size:
                raise ValueError(
                    f"图像尺寸小于 patch_size: {file_name}, "
                    f"image=({h}, {w}), patch_size={self.patch_size}"
                )

            top = random.randint(0, h - self.patch_size)
            left = random.randint(0, w - self.patch_size)

            img_sdr = img_sdr[top:top + self.patch_size, left:left + self.patch_size, :]
            img_hdr = img_hdr[top:top + self.patch_size, left:left + self.patch_size, :]

            # 随机翻转
            if random.random() > 0.5:
                img_sdr = np.flip(img_sdr, axis=0).copy()
                img_hdr = np.flip(img_hdr, axis=0).copy()

            if random.random() > 0.5:
                img_sdr = np.flip(img_sdr, axis=1).copy()
                img_hdr = np.flip(img_hdr, axis=1).copy()

            # 随机旋转 0/90/180/270
            rot_k = random.randint(0, 3)
            if rot_k > 0:
                img_sdr = np.rot90(img_sdr, k=rot_k).copy()
                img_hdr = np.rot90(img_hdr, k=rot_k).copy()

        # --- 验证 / 测试模式：整图返回，不随机裁剪 ---
        else:
            pass

        img_sdr = torch.from_numpy(img_sdr.transpose(2, 0, 1)).float()
        img_hdr = torch.from_numpy(img_hdr.transpose(2, 0, 1)).float()

        return {
            'SDR': img_sdr,
            'HDR': img_hdr,
            'name': file_name
        }