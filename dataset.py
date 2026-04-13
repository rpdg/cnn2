import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class FiberDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        """
        csv_file: labels_all.csv 的路径
        img_dir: Input 文件夹的路径
        """
        self.img_dir = img_dir
        # 读取 MATLAB 生成的 10 列标签
        # [LP01, LP11, LP21, LP02, LP31, LP12, a, n1, n2, V]
        self.data_frame = pd.read_csv(csv_file, header=None)
        
        # 定义图像预处理：转为单通道 Tensor，并进行标准归一化
        self.transform = transform if transform else transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]) 
        ])
        
        # 提取分类标签 (前 6 列: LP01, LP11, LP21, LP02, LP31, LP12)
        self.clf_labels = self.data_frame.iloc[:, 0:6].values.astype(np.float32)
        
        # 提取物理参数回归标签 (后 4 列: a, n1, n2, V)
        raw_reg_labels = self.data_frame.iloc[:, 6:10].values.astype(np.float32)
        
        # Min-Max 归一化参数：物理参数归一化 (Min-Max Scaling 到 0~1 范围)
        self.reg_min = raw_reg_labels.min(axis=0)
        self.reg_max = raw_reg_labels.max(axis=0)
        # 防止除以 0 的情况（比如某些批次参数完全一样）
        range_vals = self.reg_max - self.reg_min
        range_vals[range_vals == 0] = 1e-5 
        # 归一化到 0~1 之间
        self.reg_labels = (raw_reg_labels - self.reg_min) / range_vals

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 构造图片路径并读取为灰度图 (L 模式)
        img_name = os.path.join(self.img_dir, f"{idx + 1}.png")
        image = Image.open(img_name).convert('L')
        
        if self.transform:
            image = self.transform(image)
            
        clf_target = torch.tensor(self.clf_labels[idx])
        reg_target = torch.tensor(self.reg_labels[idx])
        
        return image, clf_target, reg_target