import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from dataset import FiberDataset
from model import MSRPNet

def train_model(resume=False):
    # --- 1. 配置参数 ---
    DATASET_PATH = 'LP_Classification_Dataset_Bessel'   # 数据集-LP_Classification_Dataset_Bessel完整，LP_Classification_Dataset_test测试1000条
    CSV_FILE = os.path.join(DATASET_PATH, 'labels_all.csv')
    IMG_DIR = os.path.join(DATASET_PATH, 'Input')

    LATEST_CHECKPOINT = "MSR_PNet_Latest.pth" # 用于恢复的实时存档
    BEST_CHECKPOINT = "MSR_PNet_Best.pth"   # 性能最好的存档

    BATCH_SIZE = 32
    EPOCHS = 50       # 轮数，现30轮，替换，最高200
    LR = 0.001        # 学习率
    LAMBDA_REG = 0.5  # 联合损失权重

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前训练设备: {device}")

    # --- 2. 加载数据 ---
    full_dataset = FiberDataset(CSV_FILE, IMG_DIR)
    train_idx, val_idx = train_test_split(range(len(full_dataset)), test_size=0.2, random_state=42)

    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_idx), batch_size=BATCH_SIZE)

    # --- 3. 初始化模型与优化器 ---
    model = MSRPNet(num_classes=6, num_physics=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    criterion_clf = nn.BCEWithLogitsLoss()
    criterion_reg = nn.MSELoss()

    best_val_acc = 0.0
    start_epoch = 0

    # --- 4. Resume 逻辑 ---
    # 逻辑：如果有 Latest，从 Latest 恢复；如果没有但有 Best，也可以从 Best 恢复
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
        # 只有在 checkpoint 中保存了 optimizer_state_dict 时才能恢复优化器
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # 恢复上次训练的进度和最佳准确率
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"恢复成功：从 Epoch {start_epoch} 继续运行。")
    elif resume:
        print(f"未找到存档文件，将从头开始训练。")
    else:
        print("新训练!")

    # --- 5. 训练循环 ---
    for epoch in range(EPOCHS):
        # print(f"进入训练第{epoch+1}轮")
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

        # print("训练结束，开始验证")

        # --- 6. 验证环节 ---
        model.eval()
        val_acc = 0
        with torch.no_grad():
            for imgs, clfs, regs in val_loader:
                imgs, clfs = imgs.to(device), clfs.to(device)
                out_clf, _ = model(imgs)
                preds = (torch.sigmoid(out_clf) > 0.5).float()
                # 统计全部 6 个模式完全预测正确的准确率
                val_acc += (preds == clfs).all(dim=1).float().mean().item()

        avg_loss = train_loss / len(train_loader)
        avg_val_acc = val_acc / len(val_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Val Acc: {avg_val_acc:.4f}")

        # 保存断点数据（每一轮都更新，用于意外中断后的恢复）
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'reg_min': full_dataset.reg_min,
            'reg_max': full_dataset.reg_max
        }
        torch.save(checkpoint, LATEST_CHECKPOINT)
        print("已保存最新模型")
        # print(f"最佳准确率{best_val_acc:.4f}")

        # 保存最佳模型
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            # 关键：将归一化的 min/max 参数一起保存，以便 test 时反推真实物理值
            checkpoint['best_val_acc'] = best_val_acc # 更新最佳值
            torch.save(checkpoint, "MSR_PNet_Best.pth")
            print(f"最佳模型已更新，准确率: {best_val_acc:.4f}")

    print(f"训练结束！最佳模型已保存为 MSR_PNet_Best.pth, 最新模型保存为{LATEST_CHECKPOINT}")

if __name__ == "__main__":
    train_model(resume=True)  #True继续，False重开