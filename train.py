import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

from dataset import FiberDataset, get_train_transform, get_val_transform
from model import MSRPNet

# 模式名称，用于评估报告
MODE_NAMES = ['LP01', 'LP11', 'LP21', 'LP02', 'LP31', 'LP12']


def evaluate(model, loader, device, criterion_clf, criterion_reg, lambda_reg,
             phase='Val'):
    """通用评估函数，返回损失、准确率、混淆矩阵、分类报告"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, clfs, regs in loader:
            imgs, clfs, regs = imgs.to(device), clfs.to(device), regs.to(device)
            out_clf, out_reg = model(imgs)

            loss_clf = criterion_clf(out_clf, clfs)
            loss_reg = criterion_reg(out_reg, regs)
            total_loss += (loss_clf + lambda_reg * loss_reg).item()

            preds = (torch.sigmoid(out_clf) > 0.5).float()
            all_preds.append(preds.cpu().numpy())
            all_labels.append(clfs.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    avg_loss = total_loss / len(loader)

    # 严格全匹配准确率（6 个模式全部正确）
    exact_acc = (all_preds == all_labels).all(axis=1).mean()

    # 每个模式的独立准确率
    per_mode_acc = (all_preds == all_labels).mean(axis=0)

    # 每个模式的混淆矩阵和分类报告
    cm_list = []
    report_list = []
    for i, name in enumerate(MODE_NAMES):
        cm = confusion_matrix(all_labels[:, i], all_preds[:, i], labels=[0, 1])
        cm_list.append(cm)
        report = classification_report(
            all_labels[:, i], all_preds[:, i],
            target_names=[f'非{name}', name], zero_division=0, output_dict=True
        )
        report_list.append(report)

    # 打印摘要
    print(f"\n--- {phase} 评估 ---")
    print(f"  总损失: {avg_loss:.4f} | 严格全匹配准确率: {exact_acc:.4f}")
    print(f"  各模式准确率:")
    for i, name in enumerate(MODE_NAMES):
        p = report_list[i][name]['precision']
        r = report_list[i][name]['recall']
        f1 = report_list[i][name]['f1-score']
        print(f"    {name}: Acc={per_mode_acc[i]:.4f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")

    return avg_loss, exact_acc, cm_list, report_list


def train_model(resume=False):
    # --- 1. 配置参数 ---
    DATASET_PATH = 'LP_Classification_Dataset_Bessel'   # 数据集
    CSV_FILE = os.path.join(DATASET_PATH, 'labels_all.csv')
    IMG_DIR = os.path.join(DATASET_PATH, 'Input')

    LATEST_CHECKPOINT = "MSR_PNet_Latest.pth"
    BEST_CHECKPOINT = "MSR_PNet_Best.pth"

    BATCH_SIZE = 32
    EPOCHS = 50
    LR = 0.001
    LAMBDA_REG = 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前训练设备: {device}")

    # --- 2. 加载数据（三分划分：train 72% / val 8% / test 20%）---
    import pandas as pd
    full_frame = pd.read_csv(CSV_FILE, header=None)
    total_len = len(full_frame)
    all_indices = list(range(total_len))

    # 先划出 20% 作为测试集
    train_val_idx, test_idx = train_test_split(
        all_indices, test_size=0.2, random_state=42)
    # 再从剩余中划出 10%（≈总体 8%）作为验证集
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.1, random_state=42)

    print(f"数据集划分: 训练 {len(train_idx)} / 验证 {len(val_idx)} / 测试 {len(test_idx)}")

    # 训练集先构建（带数据增强），计算归一化参数
    train_dataset = FiberDataset(CSV_FILE, IMG_DIR, transform=get_train_transform(),
                                 indices=train_idx)
    # 验证集和测试集使用训练集的归一化参数（防止数据泄露），不做增强
    val_dataset = FiberDataset(CSV_FILE, IMG_DIR, transform=get_val_transform(),
                               indices=val_idx,
                               reg_min=train_dataset.reg_min,
                               reg_max=train_dataset.reg_max)
    test_dataset = FiberDataset(CSV_FILE, IMG_DIR, transform=get_val_transform(),
                                indices=test_idx,
                                reg_min=train_dataset.reg_min,
                                reg_max=train_dataset.reg_max)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # --- 3. 初始化模型与优化器 ---
    model = MSRPNet(num_classes=6, num_physics=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    # 余弦退火学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    criterion_clf = nn.BCEWithLogitsLoss()
    criterion_reg = nn.MSELoss()

    best_val_acc = 0.0
    start_epoch = 0

    # --- 4. Resume 逻辑 ---
    resume_path = None
    if resume:
        if os.path.exists(LATEST_CHECKPOINT):
            resume_path = LATEST_CHECKPOINT
        elif os.path.exists(BEST_CHECKPOINT):
            resume_path = BEST_CHECKPOINT

    if resume and resume_path:
        print(f"正在从 {resume_path} 恢复训练...")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"恢复成功：从 Epoch {start_epoch} 继续运行。")
    elif resume:
        print("未找到存档文件，将从头开始训练。")
    else:
        print("新训练!")

    # --- 5. 训练循环 ---
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        train_loss = 0
        for imgs, clfs, regs in train_loader:
            imgs, clfs, regs = imgs.to(device), clfs.to(device), regs.to(device)

            optimizer.zero_grad()
            out_clf, out_reg = model(imgs)

            loss_clf = criterion_clf(out_clf, clfs)
            loss_reg = criterion_reg(out_reg, regs)
            total_loss = loss_clf + LAMBDA_REG * loss_reg

            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item()

        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # --- 6. 验证环节 ---
        val_loss, avg_val_acc, _, _ = evaluate(
            model, val_loader, device, criterion_clf, criterion_reg,
            LAMBDA_REG, phase='Val')

        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} "
              f"| Val Acc: {avg_val_acc:.4f} | LR: {current_lr:.6f}")

        # 保存断点数据
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_acc': best_val_acc,
            'reg_min': train_dataset.reg_min,
            'reg_max': train_dataset.reg_max
        }
        torch.save(checkpoint, LATEST_CHECKPOINT)

        # 保存最佳模型
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            checkpoint['best_val_acc'] = best_val_acc
            torch.save(checkpoint, BEST_CHECKPOINT)
            print(f"最佳模型已更新，准确率: {best_val_acc:.4f}")

    # --- 7. 训练结束后在测试集上做最终评估 ---
    print("\n" + "=" * 60)
    print("训练完成，加载最佳模型在测试集上进行最终评估...")
    best_ckpt = torch.load(BEST_CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])

    # 训练集评估（抽样看过拟合程度）
    evaluate(model, train_loader, device, criterion_clf, criterion_reg,
             LAMBDA_REG, phase='Train')
    # 验证集评估
    evaluate(model, val_loader, device, criterion_clf, criterion_reg,
             LAMBDA_REG, phase='Val')
    # 测试集评估
    evaluate(model, test_loader, device, criterion_clf, criterion_reg,
             LAMBDA_REG, phase='Test')

    print(f"\n训练结束！最佳模型: {BEST_CHECKPOINT}, 最新模型: {LATEST_CHECKPOINT}")


if __name__ == "__main__":
    train_model(resume=True)  # True继续，False重开
