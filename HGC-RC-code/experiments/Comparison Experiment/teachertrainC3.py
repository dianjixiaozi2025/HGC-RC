"""
train_teacher.py

Usage:
    python train_teacher.py
"""

import os
import random
import numpy as np
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.optim as optim
from copy import deepcopy

# 如果你用了 tqdm，可以取消下面注释用于更漂亮的进度显示
# from tqdm import tqdm

# ---------------------
# 配置
# ---------------------
class Parameters:
    teacher_weight = "checkpoints_cross_train/best_teacher3.pth"
    data_paths = [r"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_-5/train/500Hz_1kN/data.npy"]
    label_paths = [r"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_-5/train/500Hz_1kN/label.npy"]

SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS =10
DROPOUT=0.1#dropout 比例
LR = 1e-3
WEIGHT_DECAY = 0.2#L2 正则化系数
VALID_RATIO = 0.15
NUM_WORKERS = 7
PIN_MEMORY = True
SAVE_EVERY = 1  # 每多少 epoch 保存一次（也会保存最优模型）
GRAD_CLIP = 1.0#梯度裁剪
OUT_DIR = "checkpoints"
# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUT_DIR, exist_ok=True)
# ---------------------
# 固定随机种子（可复现）
# ---------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ---------------------
# 导入你的模型定义（假设 CrossSense 已在同一文件夹或已被导入）
# 如果模型定义在其他文件，例如 models.py，修改下面的导入路径：
# from models import CrossSense
# ---------------------
# 这里假设 CrossSense 类已经在 python path 中（你的问题里已经提供），
# 如果不是，把模型定义粘贴进来或调整导入。

try:
    from comparisonmodels import MultiChannel_2DCNN_LSTM
except Exception:
    # 备用：如果都没有，提醒用户把 CrossSense 定义放在同目录并命名为 models_cross.py
    raise ImportError(
        "无法导入 CrossSense 模型。请把 CrossSense 类放在当前目录，"
        "或者把模型定义添加到此脚本顶部，或创建 models_cross.py 并导入。"
    )

# ---------------------
# 工具函数：加载数据、构造 dataloader
# ---------------------
def load_numpy_data(data_path, label_path):
    data = np.load(data_path)    # 期望形状 (N, C, H, W)
    label = np.load(label_path)  # 期望为 one-hot (N, num_classes)
    if data.ndim != 4:
        raise ValueError(f"data shape expected (N,C,H,W), got {data.shape}")
    if label.ndim != 2:
        raise ValueError(f"label shape expected (N,num_classes), got {label.shape}")
    return data.astype(np.float32), label.astype(np.float32)

def load_multiple_datasets(data_paths, label_paths):
    """加载多个数据集并合并"""
    all_data = []
    all_labels = []
    for d_path, l_path in zip(data_paths, label_paths):
        data, label = load_numpy_data(d_path, l_path)
        all_data.append(data)
        all_labels.append(label)
    # 沿第0维合并
    data_arr = np.concatenate(all_data, axis=0)
    label_arr = np.concatenate(all_labels, axis=0)
    return data_arr, label_arr

def make_dataloaders(data_arr, label_arr, batch_size=32, valid_ratio=0.15, num_workers=4, pin_memory=True):
    # 转换 labels 为类别索引（CrossEntropy 使用）
    labels_idx = np.argmax(label_arr, axis=1).astype(np.int64)

    # 转为 torch.Tensor
    data_t = torch.from_numpy(data_arr)            # (N, C, H, W)
    labels_t = torch.from_numpy(labels_idx)       # (N,)

    dataset = TensorDataset(data_t, labels_t)
    n_total = len(dataset)
    n_valid = int(np.floor(n_total * valid_ratio))
    n_train = n_total - n_valid

    train_ds, valid_ds = random_split(dataset, [n_train, n_valid], generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, valid_loader


class EarlyStopping:
    """
    Early Stopping（早停）工具类
    -------------------------------------
    用于在验证集损失（val_loss）连续多个 epoch 未提升时，
    自动停止训练并恢复到最佳模型参数，从而避免过拟合。

    核心功能：
      1. 监听验证集损失 val_loss
      2. 若损失在 patience 内没有降低 → 触发 early stopping
      3. 自动保存最优模型状态（可选同时保存 optimizer）
      4. 可通过 restore() 恢复最优模型
    """

    def __init__(self, patience=5, verbose=True):
        """
        初始化 EarlyStopping 类

        参数：
        ----------
        patience : int
            容忍验证集损失不提升的最大 epoch 数。
            若 counter 连续达到 patience，则触发 early stop。
        verbose : bool
            是否打印提示信息。
        """
        self.patience = patience
        self.verbose = verbose

        self.counter = 0                 # 连续未提升次数
        self.best_loss = float('inf')    # 当前记录的最优验证损失
        self.best_state = None           # 保存最优模型和优化器参数
        self.early_stop = False          # 是否触发早停

    def step(self, val_loss, model, optimizer=None):
        """
        在每个验证阶段结束后调用，用于判断是否进行 early stopping。

        参数：
        ----------
        val_loss : float
            当前 epoch 的验证损失（validation loss）
        model : torch.nn.Module
            当前训练中的模型（用于保存参数）
        optimizer : torch.optim.Optimizer (可选)
            若需要保存优化器状态，一并传入
        """

        # 情况 1：有提升（val_loss 变小）
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0   # 重置未提升计数器

            # 记录当前最优模型参数（深拷贝避免引用问题）
            self.best_state = {
                'model': deepcopy(model.state_dict())
            }
            if optimizer is not None:
                self.best_state['optimizer'] = deepcopy(optimizer.state_dict())

            if self.verbose:
                print(f"  ↳ val_loss improved → {val_loss:.6f}. Saved best state.")
            if val_loss < 0.000001:  # 如果损失非常小，直接触发 early stop
                self.early_stop = True
                if self.verbose:
                    print("\n==============================")
                    print(" Early stopping triggered due to very low loss!")
                    print("==============================\n")

        # 情况 2：没有提升
        else:
            self.counter += 1
            if self.verbose:
                print(f"  ↳ no improvement ({self.counter}/{self.patience})")

            # 达到 patience → 触发 early stop
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("\n==============================")
                    print(" Early stopping triggered!")
                    print("==============================\n")

    def restore(self, model, optimizer=None):
        """
        恢复训练过程中记录下的最佳模型与优化器状态。

        参数：
        ----------
        model : torch.nn.Module
            需要恢复权重的模型实例
        optimizer : torch.optim.Optimizer (可选)
            若训练时保存了 optimizer，则恢复其状态
        """
        if self.best_state is None:
            return  # 没有保存过最优模型，不执行恢复

        # 恢复模型
        model.load_state_dict(self.best_state['model'])

        # 恢复优化器（若存在）
        if optimizer is not None and 'optimizer' in self.best_state:
            optimizer.load_state_dict(self.best_state['optimizer'])

        if self.verbose:
            print("Restored best model weights.")


# ---------------------
# 训练与验证函数（含 amp 混合精度）
# ---------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler=None,
                    use_mixup=False, use_cutmix=False, alpha=0.4, weight_decay=0.0):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        imgs, targets = batch
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # -------------------------
        # Mixup
        # -------------------------
        if use_mixup:
            lam = np.random.beta(alpha, alpha)
            index = torch.randperm(imgs.size(0)).to(device)
            imgs = lam * imgs + (1 - lam) * imgs[index]
            targets_a, targets_b = targets, targets[index]

        # -------------------------
        # CutMix
        # -------------------------
        elif use_cutmix:
            lam = np.random.beta(alpha, alpha)
            batch_size, _, H, W = imgs.size()
            index = torch.randperm(batch_size).to(device)

            cut_rat = np.sqrt(1. - lam)
            cut_w = int(W * cut_rat)
            cut_h = int(H * cut_rat)
            cx = np.random.randint(W)
            cy = np.random.randint(H)

            x1 = np.clip(cx - cut_w // 2, 0, W)
            x2 = np.clip(cx + cut_w // 2, 0, W)
            y1 = np.clip(cy - cut_h // 2, 0, H)
            y2 = np.clip(cy + cut_h // 2, 0, H)

            imgs[:, :, y1:y2, x1:x2] = imgs[index, :, y1:y2, x1:x2]
            lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
            targets_a, targets_b = targets, targets[index]

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            outputs = model(imgs)

            # -------------------------
            # Loss: mixup / cutmix
            # -------------------------
            if use_mixup or use_cutmix:
                loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
            else:
                loss = criterion(outputs, targets)

        # -------------------------
        # backward + update
        # -------------------------
        if scaler is not None:
            scaler.scale(loss).backward()
            if GRAD_CLIP is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)

        # mixup/cutmix 无法计算 acc
        if not (use_mixup or use_cutmix):
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).float().sum().item()

        total += imgs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total if total > 0 and not (use_mixup or use_cutmix) else None

    # 每次迭代后清理缓存
    torch.cuda.empty_cache()

    return epoch_loss, epoch_acc

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # pbar = tqdm(loader, desc="Valid", leave=False)
    for batch in loader:
        imgs, targets = batch
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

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
# 主函数：构造模型、优化器、循环
# ---------------------
def main(parameters):
    # 加载数据
    print(f"[{datetime.now()}] Loading data from {parameters.data_paths} and {parameters.label_paths} ...")
    data_arr, label_arr = load_multiple_datasets(parameters.data_paths, parameters.label_paths)
    print("data shape:", data_arr.shape, " label shape:", label_arr.shape)

    train_loader, valid_loader = make_dataloaders(
        data_arr, label_arr, batch_size=BATCH_SIZE, valid_ratio=VALID_RATIO,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    print(f"Train batches: {len(train_loader)}, Valid batches: {len(valid_loader)}NUM_WORKERS: {NUM_WORKERS}")

    # 构建模型
    num_classes = label_arr.shape[1]
    in_channels = data_arr.shape[1]
    model = MultiChannel_2DCNN_LSTM(in_channels=in_channels, num_classes=num_classes, dropout=DROPOUT)
    model = model.to(device)
    # 损失函数（CrossEntropy 期望 logits + class indices）
    criterion = nn.CrossEntropyLoss()

    # 优化器与调度器
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # 混合精度
    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_acc = 0.0
    best_path = parameters.teacher_weight
    early_stopper = EarlyStopping(patience=5, verbose=True)


        # 创建TensorBoard写入器
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = f"{os.path.basename(parameters.data_paths[0])}_{current_time}" if parameters.data_paths else f"experiment_{current_time}"
    log_dir = f"runs/{experiment_name}"
    
    # 创建TensorBoard写入器
    writer = SummaryWriter(log_dir=log_dir)
    
    print(f"TensorBoard logs will be saved to: {log_dir}")

    # 训练循环
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = datetime.now()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler=scaler)
        val_loss, val_acc = validate(model, valid_loader, criterion)
        scheduler.step()

        t1 = datetime.now()
        print(f"[{t1.strftime('%Y-%m-%d %H:%M:%S')}] Epoch {epoch:03d}/{NUM_EPOCHS:03d} "
              f"Train Loss: {train_loss:.8f} Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.8f} Acc: {val_acc*100:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.3e} | Time: {(t1-t0).total_seconds():.1f}s")
        # 早停检查
        early_stopper.step(val_loss, model, optimizer)
        if early_stopper.early_stop:
            break


        # 记录到TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)
        writer.add_scalar('Time/Epoch Time', (t1-t0).total_seconds(), epoch)


        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, best_path)
            print(f"  -> Saved best model to {best_path} (val_acc={val_acc:.4f})")

        # 定期保存检查点
        if epoch % SAVE_EVERY == 0:
            ckpt_path = os.path.join(OUT_DIR, f"teacher_epoch{epoch:03d}.pth")
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, ckpt_path)

    print(f"Training finished. Best val acc: {best_val_acc*100:.2f}%. Best model: {best_path}")

if __name__ == "__main__":
    #main()
    parameters=Parameters()

    main(parameters)
'''
    file_string_list = [
    "100Hz_0N",
    "100Hz_1006N",
    "100Hz_1012N",  
    "100Hz_1406N",
    "100Hz_1414N",
    "100Hz_1799N",
    "100Hz_1801N",
    "200Hz_0N",
    "200Hz_1012N",
    "200Hz_1414N",
    "200Hz_1801N",
    "300Hz_0N",
    "300Hz_1012N",
    "300Hz_1414N",
    "300Hz_1801N",
    "400Hz_0N",
    "400Hz_1012N",
    "400Hz_1414N",
    "500Hz_0N",
    "500Hz_1012N"
]
for file_string in file_string_list:
    DATA_NPY = fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/train/{file_string}/data.npy"
    LABEL_NPY = fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/train/{file_string}/label.npy"
    CKPT_PATH = f"checkpoints/best_teacher_{file_string}.pth"
    main()
'''