# 基于卷积神经网络的光纤模式识别

本项目使用 PyTorch 实现一个面向光纤 LP 模式识别的卷积神经网络系统。系统以光场强度分布图像为输入，完成：

- 光纤模式分类识别
- 模型训练、验证与测试
- 单张/批量图像推理
- 物理参数辅助回归

当前实现围绕 `MSRPNet` 展开：使用多尺度卷积输入干、ResNet18 主干、CBAM 注意力模块，以及分类/回归双头结构。

---

## 1. 项目目标

项目目标是构建一个完整、可复现的光纤模式识别流程，包括：

1. 读取已生成的光纤模式图像数据集
2. 构建训练集 / 验证集 / 测试集
3. 训练 CNN 模型进行模式识别
4. 输出分类准确率、混淆矩阵、各类别识别效果等评估指标
5. 支持对单张或批量图像做推理，并输出预测类别及置信度

---

## 2. 当前代码结构

```text
cnn2/
├─ dataset.py          # 数据集定义与数据增强
├─ model.py            # MSRPNet 模型结构
├─ train.py            # 训练 / 验证 / 测试脚本
├─ inference.py        # 单张 / 批量推理脚本
├─ REQUIREMENTS.md     # 项目需求说明
├─ 任务书.md            # 任务书
└─ LP_Classification_Dataset_Bessel/
   ├─ labels_all.csv
   └─ Input/
      ├─ 1.png
      ├─ 2.png
      └─ ...
```

---

## 3. 模型说明

### 3.1 网络结构

模型主体定义于 `model.py`。

整体流程：

```text
输入灰度图
  → MultiScaleStem（3×3 / 5×5 / 7×7 多尺度卷积）
  → MaxPool
  → ResNet18 主干（layer1 ~ layer4）
  → CBAM 注意力模块
  → 全局平均池化
  → 分类头（6 维）
  → 回归头（4 维）
```

### 3.2 输出含义

- 分类头：输出 6 个模式的预测结果
- 回归头：输出 4 个物理参数预测值

当前模式名称定义见 `train.py:14` 和 `inference.py:8`：

- LP01
- LP11
- LP21
- LP02
- LP31
- LP12

当前物理参数定义见 `inference.py:9`：

- a（纤芯半径）
- n1（芯折射率）
- n2（包层折射率）
- V（归一化频率）

---

## 4. 数据格式要求

### 4.1 图像目录

数据集默认路径写在 `train.py:76-78`：

```python
DATASET_PATH = 'LP_Classification_Dataset_Bessel'
CSV_FILE = os.path.join(DATASET_PATH, 'labels_all.csv')
IMG_DIR = os.path.join(DATASET_PATH, 'Input')
```

图像文件默认按数字顺序命名：

```text
Input/
├─ 1.png
├─ 2.png
├─ 3.png
└─ ...
```

### 4.2 标签文件

`labels_all.csv` 每行对应一个样本，共 10 列：

```text
[LP01, LP11, LP21, LP02, LP31, LP12, a, n1, n2, V]
```

其中：

- 前 6 列：模式标签
- 后 4 列：物理参数

---

## 5. 数据预处理与增强

定义于 `dataset.py`。

### 训练集增强

当前训练集包含以下增强：

- 随机旋转
- 随机平移
- 随机缩放
- 随机高斯模糊
- 随机高斯噪声
- 强度归一化

### 验证集 / 测试集

- 不做增强
- 仅做张量转换和归一化

### 回归标签归一化

物理参数使用 Min-Max 归一化到 `[0, 1]`。

为避免数据泄露：

- `reg_min` / `reg_max` 只用训练集计算
- 验证集和测试集复用训练集的归一化参数

---

## 6. 训练说明

训练脚本：`train.py`

### 6.1 直接运行

```bash
python train.py
```

当前默认行为见 `train.py:226`：

```python
train_model(resume=True)
```

即：

- 若存在 `MSR_PNet_Latest.pth` 或 `MSR_PNet_Best.pth`，则尝试断点续训
- 若不存在，则从头开始训练

### 6.2 训练流程

训练脚本完成以下工作：

- 构建训练集 / 验证集 / 测试集
- 初始化模型、损失函数、优化器
- 使用 `CosineAnnealingLR` 学习率调度器
- 每轮保存最新 checkpoint
- 根据验证集表现保存最佳模型
- 训练结束后在训练集、验证集、测试集上统一评估

### 6.3 默认划分

当前划分方式：

- 训练集：72%
- 验证集：8%
- 测试集：20%

---

## 7. 模型保存文件

训练过程中会生成：

- `MSR_PNet_Latest.pth`：最新 checkpoint，用于断点续训
- `MSR_PNet_Best.pth`：验证集表现最佳的模型

checkpoint 中包含：

- 模型参数
- 优化器状态
- 学习率调度器状态
- 当前 epoch
- 最佳验证准确率
- 回归归一化参数 `reg_min` / `reg_max`

---

## 8. 评估指标

训练和测试阶段当前输出：

- 总损失
- 严格全匹配准确率（6 个模式全部预测正确）
- 各模式独立准确率
- 各类别 Precision / Recall / F1
- 每个模式的混淆矩阵

评估逻辑位于 `train.py:17-71`。

---

## 9. 推理说明

推理脚本：`inference.py`

### 9.1 单张图像推理

```bash
python inference.py path/to/image.png
```

### 9.2 批量图像推理

```bash
python inference.py img1.png img2.png img3.png
```

### 9.3 指定模型文件

```bash
python inference.py path/to/image.png --checkpoint MSR_PNet_Best.pth
```

### 9.4 推理输出

推理结果会输出：

- 每个模式是否存在
- 每个模式的置信度
- 4 个物理参数的预测值

若 checkpoint 中包含 `reg_min` / `reg_max`，则回归输出会自动反归一化到真实物理量范围。

---

## 10. 依赖环境

建议使用 Python 3.10+。

主要依赖包括：

- torch
- torchvision
- numpy
- pandas
- pillow
- scikit-learn

可参考以下安装方式：

```bash
pip install torch torchvision numpy pandas pillow scikit-learn
```

如果你使用 CUDA 版本的 PyTorch，请根据本机环境安装对应版本。

---

## 11. 当前实现与任务书对照

当前 Python 工程已经完成以下部分：

- 数据集读取与构建
- 训练 / 验证 / 测试流程
- 模型评估
- 推理脚本
- 数据增强
- checkpoint 保存与恢复

当前尚未在本仓库中看到的内容：

- 数据生成脚本（任务书中要求结合 COMSOL / MATLAB 批量生成）
- 模式理论与标签定义的独立文档化整理
- 实验结果报告
- 结果可视化脚本

因此，本仓库的 **Python 训练与推理主流程已经基本成型**，但如果按任务书完整交付标准，还建议补齐以上文档和生成脚本。

---

## 12. 注意事项

1. `train.py` 默认会尝试续训，如需强制从头训练，可将入口改为：

```python
train_model(resume=False)
```

2. 当前模型是 **分类 + 回归双任务结构**。如果后续任务只要求纯模式分类，可考虑将回归头改为可选模块。

3. 当前评估重点是分类性能；若后续需要论文或结题报告，建议增加：

- 训练曲线可视化
- 混淆矩阵图像保存
- 回归误差统计
- 不同增强策略对比实验
- 不同模型结构对比实验

---

## 13. 快速开始

### 训练

```bash
python train.py
```

### 推理

```bash
python inference.py LP_Classification_Dataset_Bessel/Input/1.png
```

---

## 14. 后续可改进方向

- 增加命令行参数支持（如 `--resume`、`--epochs`、`--batch-size`）
- 保存训练曲线与混淆矩阵图片
- 增加结果可视化脚本
- 支持更多 LP 模式类别
- 将数据生成流程纳入同一工程

