import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import resnet18, ResNet18_Weights

# --- 引入注意力机制: CBAM 模块 ---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(x_cat)
        return self.sigmoid(out)

class CBAM(nn.Module):
    def __init__(self, in_planes):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes)  #现输入512
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)  #1过通道注意力（Channel Attention），权重乘回原x
        x = x * self.sa(x)  #2过空间注意力（Spatial Attention），权重乘回原x
        return x

# --- 多尺度输入干 (提取复杂模式的不同空间频率) ---
class MultiScaleStem(nn.Module):
    def __init__(self):
        super(MultiScaleStem, self).__init__()  #替换原stem的多尺度输入干
        self.conv3 = nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(1, 16, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(1, 32, kernel_size=7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x3 = self.conv3(x)
        x5 = self.conv5(x)
        x7 = self.conv7(x)
        out = torch.cat([x3, x5, x7], dim=1) # 融合输出 64 个通道，匹配 ResNet
        return self.relu(self.bn(out)) #经过三卷积，融合，bn，relu

# --- MSR-PNet 主体架构 ---
class MSRPNet(nn.Module):
    def __init__(self, num_classes=6, num_physics=4):
        super(MSRPNet, self).__init__()
        
        # 加载预训练的ResNet18
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # 替换原始 conv1 为多尺度干
        self.stem = MultiScaleStem()
        
        # 继承 ResNet18 的核心层
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # 在深层特征后加入 CBAM 注意力
        self.attention = CBAM(512)
        self.avgpool = resnet.avgpool
        
        # 双任务解耦头
        self.clf_head = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
            # 这里不加 Sigmoid，交由 BCEWithLogitsLoss 处理（数值稳定性
        )
        
        self.reg_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_physics),  #可调大，256
            nn.Sigmoid() # 标签已 Min-Max 归一化到 0~1 之间，所以用 Sigmoid
        )

    def forward(self, x):
        # 骨干特征提取
        x = self.stem(x)
    #     x = resnet.maxpool(x) if hasattr(resnet, 'maxpool') else nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 注意力增强与池化
        x = self.attention(x)  #CBAM 注意力
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # 双分支输出
        clf_out = self.clf_head(x)  #分类任务
        reg_out = self.reg_head(x)  #物理系数回归
        
        return clf_out, reg_out