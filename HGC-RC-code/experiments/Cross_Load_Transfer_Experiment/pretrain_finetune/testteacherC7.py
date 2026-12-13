# testteacherC0.py

import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

try:
    from CrossSenseteacher import CrossSense_without_mHC as CrossSense
except ImportError:
    raise ImportError("请将 CrossSense_Res 放在 CrossSenseteacher.py 中")

class Parameterstest:
    teacher_weight = "checkpoints/best_model.pth"
    out_dir_txt = "cm_report.txt"
    out_cm_dir = "cm_matrix.png"
    data_npy = ""
    label_npy = ""

BATCH_SIZE = 64
NUM_WORKERS = 2
PIN_MEMORY = True
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(SEED)

def load_numpy_data(data_path, label_path):
    data = np.load(data_path).astype(np.float32)
    label_arr = np.load(label_path).astype(np.float32)
    labels_idx = np.argmax(label_arr, axis=1).astype(np.int64)
    return data, label_arr, labels_idx

def build_loader(data, labels_idx, batch_size=64):
    dataset = TensorDataset(torch.from_numpy(data), torch.from_numpy(labels_idx))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    return loader

@torch.no_grad()
def run_test(model, loader, class_names, out_txt=None, out_cm=None):
    model.eval()
    all_preds, all_targets = [], []
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())
    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    acc = accuracy_score(all_targets, all_preds)

    if out_txt is not None:
        report = classification_report(all_targets, all_preds,
                                       target_names=class_names, digits=4)
        with open(out_txt, "w") as f:
            f.write(f"Accuracy: {acc:.4f}\n\n")
            f.write(report)

    if out_cm is not None:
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
        plt.savefig(out_cm, dpi=300, bbox_inches="tight")
        plt.close()

    return acc

def main(params):
    print(f"Loading test data...")
    data_arr, label_arr, labels_idx = load_numpy_data(params.data_npy, params.label_npy)
    num_classes = label_arr.shape[1]
    in_channels = data_arr.shape[1]
    class_names = [f"Class_{i}" for i in range(num_classes)]

    loader = build_loader(data_arr, labels_idx, batch_size=BATCH_SIZE)

    model = CrossSense(in_channels=in_channels, num_classes=num_classes).to(device)
    ckpt = torch.load(params.teacher_weight, map_location=device)
    state_dict = ckpt.get('model_state', ckpt)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
        print("Loaded with strict=False")

    acc = run_test(model, loader, class_names, params.out_dir_txt, params.out_cm_dir)
    return acc