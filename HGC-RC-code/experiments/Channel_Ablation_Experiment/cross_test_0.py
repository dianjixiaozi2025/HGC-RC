"""
test_teacher.py
Usage:
    python test_teacher.py
"""

import os
import numpy as np
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

# ---------------------
# 配置
# ---------------------

class Parameterstest:
    teacher_weight = "checkpoints_cross_train.py/best_teacher.pth"
    num_workers = 4
    out_dir_txt = "checkpoints_cross_train.py/cm_report-2db.txt" # 模型保存路径
    out_cm_dir = "checkpoints_cross_train.py/cm_matrix-2db.png"
    data_npy = r"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/data_-2.npy"
    label_npy = r"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/label_-2.npy"

NUM_WORKERS = 4
BATCH_SIZE = 64

PIN_MEMORY = True
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------
# 固定随机种子
# ---------------------
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ---------------------
# 导入模型
# ---------------------
try:
    from CrossSenseteacher import CrossSense     # ★ 多通道教师模型
except:
    raise ImportError("未能导入 CrossSense，请保证 CrossSenseteacher.py 文件存在并包含该类。")

# ---------------------
# 数据加载
# ---------------------
def load_numpy_data(data_path, label_path):
    data = np.load(data_path).astype(np.float32)      # (N,C,H,W)
    label = np.load(label_path).astype(np.float32)    # one-hot
    labels_idx = np.argmax(label, axis=1).astype(np.int64)
    return data, labels_idx

def build_loader(data, labels):
    dataset = TensorDataset(
        torch.from_numpy(data),
        torch.from_numpy(labels)
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS,
                        pin_memory=PIN_MEMORY)
    return loader

# ---------------------
# 测试分类报告 + 混淆矩阵
# ---------------------
@torch.no_grad()
    #out_dir_txt = "checkpoints_cross_train.py/cm_report.txt" # 模型保存路径
    #out_cm_dir = "checkpoints_cross_train.py/cm_matrix.png"
def run_test(model, loader, class_names, out_txt_path, out_cm_path, *, return_metrics=False):
    model.eval()

    all_preds = []
    all_targets = []

    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        outputs = model(imgs)
        preds = outputs.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    # ===== Accuracy（唯一返回值）=====
    acc = accuracy_score(all_targets, all_preds)

    # ===== Classification report（仅提取 F1）=====
    report_dict = classification_report(
        all_targets,
        all_preds,
        target_names=class_names,
        digits=4,
        output_dict=True
    )

    macro_f1 = report_dict["macro avg"]["f1-score"]
    weighted_f1 = report_dict["weighted avg"]["f1-score"]

    # ===== 写入 TXT =====
    with open(out_txt_path, "w") as f:
        f.write(f"Accuracy       : {acc:.4f}\n")
        f.write(f"Macro F1-score : {macro_f1:.4f}\n")
        f.write(f"Weighted F1    : {weighted_f1:.4f}\n")

    # ===== 混淆矩阵 =====
    cm = confusion_matrix(all_targets, all_preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=12)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    fig.colorbar(im, ax=ax)
    plt.savefig(out_cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    if return_metrics:
        return {"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}
    return acc


# ---------------------
# 主函数
# ---------------------
def main(parameterstest):
    print(f"[{datetime.now()}] Loading data...")
    data_arr, label_idx = load_numpy_data(parameterstest.data_npy, parameterstest.label_npy)

    num_classes = len(np.unique(label_idx))
    class_names = [f"Class_{i}" for i in range(num_classes)]

    print("Dataset loaded:", data_arr.shape, "labels:", label_idx.shape)

    # 直接使用完整数据作为测试集（与 student 测试一致，例如 800 条）
    test_loader = build_loader(data_arr, label_idx)

    # 构建教师模型
    in_channels = data_arr.shape[1]
    model = CrossSense(in_channels=in_channels, num_classes=num_classes).to(device)

    # 加载最佳权重
    if not os.path.exists(parameterstest.teacher_weight):
        raise FileNotFoundError(f"未找到 {parameterstest.teacher_weight}，请先运行 train_teacher.py")

    ckpt = torch.load(parameterstest.teacher_weight, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint from {parameterstest.teacher_weight} (val_acc={ckpt['val_acc']:.4f})")
    # 测试集分类报告 + 混淆矩阵
    acc = run_test(model, test_loader, class_names, parameterstest.out_dir_txt, parameterstest.out_cm_dir)
    return acc


    
if __name__ == "__main__":

    parameterstest = Parameterstest()
    main(parameterstest)
