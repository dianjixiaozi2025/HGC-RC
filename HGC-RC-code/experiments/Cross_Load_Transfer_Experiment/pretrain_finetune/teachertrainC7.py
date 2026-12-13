# teachertrainC0.py
# 支持预训练（从头训练）和微调（加载预训练权重继续训练）

import os
import random
import numpy as np
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.optim as optim
from copy import deepcopy

# 导入您的模型（请确保 CrossSense_Res 在 CrossSenseteacher 中定义）
try:
    from CrossSenseteacher import CrossSense_without_mHC as CrossSense
except ImportError:
    raise ImportError("请将 CrossSense_Res 类放在 CrossSenseteacher.py 中并确保可导入")

# ---------------------
# 配置参数类
# ---------------------
class Parameters:
    # 数据路径
    data_paths = []          # 训练数据 .npy 路径列表
    label_paths = []         # 训练标签 .npy 路径列表

    # 模型保存/加载
    teacher_weight = "checkpoints/best_model.pth"   # 最终保存的权重路径（预训练或微调后）

    # 预训练权重（若为 None 则从头训练）
    pretrained_weight = None

    # 模式控制
    finetune = False         # 是否微调（若为 True，则使用 finetune_* 超参数）
    freeze_backbone = False  # 是否冻结特征提取层（仅微调全连接层）

    # 通用超参数
    batch_size = 64
    valid_ratio = 0.15
    dropout = 0.05
    grad_clip = 1.0
    num_workers = 0
    pin_memory = True

    # 预训练超参数
    num_epochs = 10
    lr = 1e-3
    weight_decay = 0.5
    patience = 5

    # 微调超参数
    finetune_lr = 1e-4
    finetune_epochs = 3
    finetune_weight_decay = 0.1
    finetune_patience = 10

# 全局设置
SEED = 42
OUT_DIR = "checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(SEED)

# ---------------------
# 数据加载工具
# ---------------------
def load_numpy_data(data_path, label_path):
    data = np.load(data_path).astype(np.float32)
    label = np.load(label_path).astype(np.float32)
    if data.ndim != 4:
        raise ValueError(f"data shape expected (N,C,H,W), got {data.shape}")
    if label.ndim != 2:
        raise ValueError(f"label shape expected (N,num_classes), got {label.shape}")
    return data, label

def load_multiple_datasets(data_paths, label_paths):
    all_data, all_labels = [], []
    for d_path, l_path in zip(data_paths, label_paths):
        data, label = load_numpy_data(d_path, l_path)
        all_data.append(data)
        all_labels.append(label)
    data_arr = np.concatenate(all_data, axis=0)
    label_arr = np.concatenate(all_labels, axis=0)
    return data_arr, label_arr

def make_dataloaders(data_arr, label_arr, batch_size=32, valid_ratio=0.15,
                     num_workers=4, pin_memory=True):
    labels_idx = np.argmax(label_arr, axis=1).astype(np.int64)
    data_t = torch.from_numpy(data_arr)
    labels_t = torch.from_numpy(labels_idx)
    dataset = TensorDataset(data_t, labels_t)
    n_total = len(dataset)
    n_valid = int(np.floor(n_total * valid_ratio))
    n_train = n_total - n_valid
    train_ds, valid_ds = random_split(dataset, [n_train, n_valid],
                                      generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, valid_loader

class EarlyStopping:
    def __init__(self, patience=5, verbose=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float('inf')
        self.best_state = None
        self.early_stop = False

    def step(self, val_loss, model, optimizer=None):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = {'model': deepcopy(model.state_dict())}
            if optimizer is not None:
                self.best_state['optimizer'] = deepcopy(optimizer.state_dict())
            if self.verbose:
                print(f"  ↳ val_loss improved → {val_loss:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"  ↳ no improvement ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered!")

    def restore(self, model, optimizer=None):
        if self.best_state is None:
            return
        model.load_state_dict(self.best_state['model'])
        if optimizer is not None and 'optimizer' in self.best_state:
            optimizer.load_state_dict(self.best_state['optimizer'])
        if self.verbose:
            print("Restored best model.")

# ---------------------
# 训练与验证
# ---------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler=None, grad_clip=1.0):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            outputs = model(imgs)
            loss = criterion(outputs, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).float().sum().item()
        total += imgs.size(0)
    epoch_loss = running_loss / total
    epoch_acc = correct / total if total > 0 else 0.0
    torch.cuda.empty_cache()
    return epoch_loss, epoch_acc

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).float().sum().item()
        total += imgs.size(0)
    epoch_loss = running_loss / total
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc

# ---------------------
# 主训练函数
# ---------------------
def main(params):
    print(f"[{datetime.now()}] Loading data from {params.data_paths}...")
    data_arr, label_arr = load_multiple_datasets(params.data_paths, params.label_paths)
    print(f"Data shape: {data_arr.shape}, Label shape: {label_arr.shape}")

    train_loader, valid_loader = make_dataloaders(
        data_arr, label_arr,
        batch_size=params.batch_size,
        valid_ratio=params.valid_ratio,
        num_workers=params.num_workers,
        pin_memory=params.pin_memory
    )
    print(f"Train batches: {len(train_loader)}, Valid batches: {len(valid_loader)}")

    num_classes = label_arr.shape[1]
    in_channels = data_arr.shape[1]
    model = CrossSense(in_channels=in_channels, num_classes=num_classes, dropout=params.dropout)
    model.to(device)

    # 加载预训练权重（若有）
    if params.pretrained_weight is not None and os.path.exists(params.pretrained_weight):
        print(f"Loading pretrained weights from {params.pretrained_weight}")
        ckpt = torch.load(params.pretrained_weight, map_location=device)
        state_dict = ckpt.get('model_state', ckpt)
        try:
            model.load_state_dict(state_dict, strict=True)
            print("Loaded successfully (strict=True)")
        except RuntimeError:
            model.load_state_dict(state_dict, strict=False)
            print("Loaded with strict=False (some layers mismatched)")

    # 配置优化器、调度器、早停
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    if params.freeze_backbone:
        for name, param in model.named_parameters():
            # 只保留 head 模块的参数可训练
            param.requires_grad = name.startswith("head.")
        print("Backbone frozen, only classifier (head) updated.")


        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=params.finetune_lr,
            weight_decay=params.finetune_weight_decay
        )
        epochs = params.finetune_epochs
        patience = params.finetune_patience
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        print("=== Pretrain mode ===")
        optimizer = optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
        epochs = params.num_epochs
        patience = params.patience
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    early_stopper = EarlyStopping(patience=patience, verbose=True)
    best_val_acc = 0.0
    save_path = params.teacher_weight
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = datetime.now()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler=scaler, grad_clip=params.grad_clip
        )
        val_loss, val_acc = validate(model, valid_loader, criterion)
        scheduler.step()
        t1 = datetime.now()
        print(f"[{t1.strftime('%Y-%m-%d %H:%M:%S')}] Epoch {epoch:03d}/{epochs:03d} "
              f"Train Loss: {train_loss:.6f} Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.6f} Acc: {val_acc*100:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.3e} | Time: {(t1-t0).total_seconds():.1f}s")

        early_stopper.step(val_loss, model, optimizer)
        if early_stopper.early_stop:
            break

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, save_path)
            print(f"  -> Saved best model to {save_path} (val_acc={val_acc:.4f})")

    early_stopper.restore(model, optimizer)
    print(f"Training finished. Best val acc: {best_val_acc*100:.2f}%")