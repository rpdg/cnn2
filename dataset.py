import os
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
import torchvision.transforms as transforms


def get_train_transform():
    """训练集数据增强：旋转、平移、缩放、模糊、噪声"""
    return transforms.Compose([
        transforms.RandomRotation(15),                          # 旋转 ±15°
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05),  # 平移 ±5%
                                scale=(0.9, 1.1)),              # 缩放 90%~110%
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))  # 模糊
        ], p=0.3),
        transforms.ToTensor(),
        AddGaussianNoise(mean=0.0, std=0.02, p=0.3),           # 高斯噪声
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_val_transform():
    """验证/测试集预处理：仅标准化，不做增强"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


class AddGaussianNoise:
    """在 Tensor 上添加高斯噪声的自定义变换"""
    def __init__(self, mean=0.0, std=0.02, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(tensor) * self.std + self.mean
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor


class FiberDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, indices=None,
                 reg_min=None, reg_max=None):
        """
        csv_file: labels_all.csv 的路径
        img_dir: Input 文件夹的路径
        indices: 使用的样本索引（用于 train/val/test 划分）
        reg_min/reg_max: 外部传入的归一化参数（验证集/测试集应使用训练集的值）
        """
        self.img_dir = img_dir
        # 读取 MATLAB 生成的 10 列标签
        # [LP01, LP11, LP21, LP02, LP31, LP12, a, n1, n2, V]
        full_frame = pd.read_csv(csv_file, header=None)

        # 如果指定了 indices，只取对应的子集
        if indices is not None:
            self.indices = np.array(indices)
            self.data_frame = full_frame.iloc[indices].reset_index(drop=True)
        else:
            self.indices = np.arange(len(full_frame))
            self.data_frame = full_frame

        # 图像预处理
        self.transform = transform if transform else get_val_transform()

        # 提取分类标签 (前 6 列: LP01, LP11, LP21, LP02, LP31, LP12)
        self.clf_labels = self.data_frame.iloc[:, 0:6].values.astype(np.float32)

        # 提取物理参数回归标签 (后 4 列: a, n1, n2, V)
        raw_reg_labels = self.data_frame.iloc[:, 6:10].values.astype(np.float32)

        # Min-Max 归一化：使用外部参数（防止数据泄露）或自行计算（仅训练集）
        if reg_min is not None and reg_max is not None:
            self.reg_min = reg_min
            self.reg_max = reg_max
        else:
            self.reg_min = raw_reg_labels.min(axis=0)
            self.reg_max = raw_reg_labels.max(axis=0)

        # 防止除以 0 的情况
        range_vals = self.reg_max - self.reg_min
        range_vals[range_vals == 0] = 1e-5
        # 归一化到 0~1 之间
        self.reg_labels = (raw_reg_labels - self.reg_min) / range_vals

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 用原始索引构造图片路径（图片命名从 1 开始）
        original_idx = self.indices[idx]
        img_name = os.path.join(self.img_dir, f"{original_idx + 1}.png")
        image = Image.open(img_name).convert('L')

        if self.transform:
            image = self.transform(image)

        clf_target = torch.tensor(self.clf_labels[idx])
        reg_target = torch.tensor(self.reg_labels[idx])

        return image, clf_target, reg_target
