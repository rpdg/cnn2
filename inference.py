import os
import torch
import numpy as np
from PIL import Image
from model import MSRPNet
from dataset import get_val_transform

MODE_NAMES = ['LP01', 'LP11', 'LP21', 'LP02', 'LP31', 'LP12']
PHYSICS_NAMES = ['a (纤芯半径)', 'n1 (芯折射率)', 'n2 (包层折射率)', 'V (归一化频率)']


def load_model(checkpoint_path, device=None):
    """加载训练好的模型和归一化参数"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MSRPNet(num_classes=6, num_physics=4).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    reg_min = checkpoint.get('reg_min', None)
    reg_max = checkpoint.get('reg_max', None)

    return model, device, reg_min, reg_max


def predict_single(model, image_path, device, reg_min=None, reg_max=None):
    """对单张图像进行推理，返回模式预测与物理参数"""
    transform = get_val_transform()
    image = Image.open(image_path).convert('L')
    img_tensor = transform(image).unsqueeze(0).to(device)  # [1, 1, H, W]

    with torch.no_grad():
        out_clf, out_reg = model(img_tensor)

    # 分类结果：置信度 + 二值预测
    probs = torch.sigmoid(out_clf).cpu().numpy()[0]
    preds = (probs > 0.5).astype(int)

    # 回归结果：反归一化到真实物理值
    reg_vals = out_reg.cpu().numpy()[0]
    if reg_min is not None and reg_max is not None:
        range_vals = reg_max - reg_min
        range_vals[range_vals == 0] = 1e-5
        reg_vals = reg_vals * range_vals + reg_min

    return preds, probs, reg_vals


def predict_batch(model, image_paths, device, reg_min=None, reg_max=None):
    """对多张图像进行批量推理"""
    transform = get_val_transform()
    tensors = []
    for path in image_paths:
        image = Image.open(path).convert('L')
        tensors.append(transform(image))

    batch = torch.stack(tensors).to(device)

    with torch.no_grad():
        out_clf, out_reg = model(batch)

    probs = torch.sigmoid(out_clf).cpu().numpy()
    preds = (probs > 0.5).astype(int)

    reg_vals = out_reg.cpu().numpy()
    if reg_min is not None and reg_max is not None:
        range_vals = reg_max - reg_min
        range_vals[range_vals == 0] = 1e-5
        reg_vals = reg_vals * range_vals + reg_min

    return preds, probs, reg_vals


def print_result(image_path, preds, probs, reg_vals):
    """格式化打印单条推理结果"""
    print(f"\n图像: {image_path}")
    print("  模式识别结果:")
    for i, name in enumerate(MODE_NAMES):
        status = "存在" if preds[i] == 1 else "不存在"
        print(f"    {name}: {status}  (置信度: {probs[i]:.4f})")
    print("  物理参数预测:")
    for i, name in enumerate(PHYSICS_NAMES):
        print(f"    {name}: {reg_vals[i]:.6f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="光纤模式识别推理")
    parser.add_argument("images", nargs="+", help="待推理的图像路径（支持多张）")
    parser.add_argument("--checkpoint", default="MSR_PNet_Best.pth",
                        help="模型权重路径 (默认: MSR_PNet_Best.pth)")
    args = parser.parse_args()

    model, device, reg_min, reg_max = load_model(args.checkpoint)
    print(f"已加载模型: {args.checkpoint}，设备: {device}")

    if len(args.images) == 1:
        preds, probs, reg_vals = predict_single(
            model, args.images[0], device, reg_min, reg_max)
        print_result(args.images[0], preds, probs, reg_vals)
    else:
        all_preds, all_probs, all_regs = predict_batch(
            model, args.images, device, reg_min, reg_max)
        for i, path in enumerate(args.images):
            print_result(path, all_preds[i], all_probs[i], all_regs[i])

    print(f"\n共推理 {len(args.images)} 张图像。")
