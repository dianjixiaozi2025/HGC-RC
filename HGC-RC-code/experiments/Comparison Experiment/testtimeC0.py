"""
test_teacher.py
Usage:
    python test_teacher.py
"""

import os
import time
import numpy as np
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

# ---------------------
# 配置
# ---------------------400Hz_1414N


class Parameterstest:
    #teacher_weight = "checkpoints/best_teacher.pth"
    out_dir_txt = "checkpoints_cross_train/cm_report5db.txt"  # 模型保存路径
    out_cm_dir = "checkpoints_cross_train/cm_matrix5db.png"
    teacher_weight = "checkpoints_cross_train/best_c0_-5dB.pth"
    data_npy = r"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_-5/test/500Hz_1kN/data.npy"
    label_npy = r"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_-5/test/500Hz_1kN/label.npy"


BATCH_SIZE = 64
NUM_WORKERS = 2  # 数据加载工作进程数，不要用作类别数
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
    from CrossSenseteacher import CrossSense
except:
    raise ImportError("未能导入 CrossSense，请保证 CrossSenseteacher.py 文件存在并包含该类。")


# ---------------------
# 【新增】单样本推理延迟测量（batch=1）
# ---------------------
@torch.no_grad()
def measure_single_sample_latency(model, input_shape, num_warmup=20, num_test=100):
    """
    测量单样本（batch_size=1）的平均推理耗时，包含数据在GPU上的前向传播
    :param model: 已加载到device的模型
    :param input_shape: 单个样本的形状 (C, H, W)
    :param num_warmup: 预热次数
    :param num_test: 正式测试次数
    :return: 平均耗时(ms), 标准差(ms)
    """
    model.eval()
    # 构造虚拟输入，提前放到设备上，排除数据搬运时间
    dummy_input = torch.randn(1, *input_shape).to(device)

    # 预热：消除首次显存分配、算子优化的开销
    for _ in range(num_warmup):
        _ = model(dummy_input)

    time_list = []
    if device.type == "cuda":
        # GPU 高精度计时
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        for _ in range(num_test):
            starter.record()
            _ = model(dummy_input)
            ender.record()
            torch.cuda.synchronize()  # 等待GPU执行完成
            time_list.append(starter.elapsed_time(ender))  # 单位：毫秒
    else:
        # CPU 高精度计时
        for _ in range(num_test):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            time_list.append((t1 - t0) * 1000)  # 转毫秒

    time_arr = np.array(time_list)
    mean_ms = np.mean(time_arr)
    std_ms = np.std(time_arr)
    return mean_ms, std_ms


# ---------------------
# 数据加载 - 与训练代码保持一致
# ---------------------
def load_numpy_data(data_path, label_path):
    """加载数据，与训练代码保持一致"""
    data = np.load(data_path).astype(np.float32)      # (N, C, H, W)
    label_arr = np.load(label_path).astype(np.float32)  # one-hot 编码，形状为 (N, num_classes)
    
    print(f"数据形状: {data.shape}")
    print(f"标签形状: {label_arr.shape}")
    print(f"标签是one-hot编码，维度为: {label_arr.shape[1]}")
    
    # 验证是否是有效的one-hot编码
    row_sums = np.sum(label_arr, axis=1)
    if not np.allclose(row_sums, 1.0):
        print(f"警告: 标签行和不为1，最小值: {np.min(row_sums)}, 最大值: {np.max(row_sums)}")
    
    # 提取类别索引，用于DataLoader
    labels_idx = np.argmax(label_arr, axis=1).astype(np.int64)
    
    return data, label_arr, labels_idx

def build_loader(data, labels_idx):
    """构建数据加载器"""
    dataset = TensorDataset(
        torch.from_numpy(data),
        torch.from_numpy(labels_idx)
    )
    loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE,
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    return loader

# ---------------------
# 测试分类报告 + 混淆矩阵 + 推理耗时统计
# ---------------------
@torch.no_grad()
def run_test(model, loader, class_names, out_txt_path, out_cm_path):
    model.eval()

    all_preds = []
    all_targets = []

    # 新增：批量推理耗时统计
    total_infer_time = 0.0
    total_samples = 0

    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        # ---- 计时开始 ----
        if device.type == "cuda":
            torch.cuda.synchronize()
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
        else:
            t_start = time.perf_counter()

        outputs = model(imgs)
        preds = outputs.argmax(dim=1)

        # ---- 计时结束 ----
        if device.type == "cuda":
            ender.record()
            torch.cuda.synchronize()
            batch_time_s = starter.elapsed_time(ender) / 1000  # 毫秒转秒
        else:
            t_end = time.perf_counter()
            batch_time_s = t_end - t_start

        total_infer_time += batch_time_s
        total_samples += imgs.size(0)

        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    # 计算批量模式下的平均单样本耗时与吞吐量
    avg_sample_time_ms = (total_infer_time / total_samples) * 1000
    throughput = total_samples / total_infer_time

    # ===== Accuracy =====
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
        f.write(f"\n=== 批量推理性能 (batch={BATCH_SIZE}) ===\n")
        f.write(f"总样本数: {total_samples}\n")
        f.write(f"总推理耗时: {total_infer_time:.4f} s\n")
        f.write(f"平均单样本耗时: {avg_sample_time_ms:.4f} ms\n")
        f.write(f"推理吞吐量: {throughput:.2f} samples/s\n")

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

    return acc, avg_sample_time_ms, throughput

# ---------------------
# 主函数 - 与训练代码保持一致
# ---------------------
def main(parameterstest):
    print(f"[{datetime.now()}] Loading data...")
    
    # 加载数据，获取one-hot标签和类别索引
    data_arr, label_arr, label_idx = load_numpy_data(parameterstest.data_npy, parameterstest.label_npy)
    
    # 从one-hot标签获取类别数，与训练代码保持一致
    num_classes = label_arr.shape[1]
    
    print(f"\n=== 数据统计 ===")
    print(f"数据形状: {data_arr.shape}")
    print(f"one-hot标签形状: {label_arr.shape}")
    print(f"类别数: {num_classes}")
    print(f"类别索引形状: {label_idx.shape}")
    print(f"出现的类别: {np.unique(label_idx)}")
    print(f"每个类别的样本数:")
    for i in range(num_classes):
        count = np.sum(label_idx == i)
        if count > 0:
            print(f"  类别 {i}: {count} 个样本")
    
    # 创建类别名称
    class_names = [f"Class_{i}" for i in range(num_classes)]
    
    # 构建数据加载器
    test_loader = build_loader(data_arr, label_idx)

    # 构建教师模型 - 使用从数据中获取的类别数
    in_channels = data_arr.shape[1]
    model = CrossSense(in_channels=in_channels, num_classes=num_classes).to(device)
    print(f"\n创建模型: 输入通道={in_channels}, 输出类别={num_classes}")

    # 加载最佳权重
    if not os.path.exists(parameterstest.teacher_weight):
        raise FileNotFoundError(f"未找到 {parameterstest.teacher_weight}，请先运行 train_teacher.py")

    ckpt = torch.load(parameterstest.teacher_weight, map_location=device)
    
    # 检查检查点中的类别数与当前模型是否匹配
    if 'head.4.weight' in ckpt["model_state"]:
        ckpt_num_classes = ckpt["model_state"]['head.4.weight'].shape[0]
        print(f"检查点中的模型是 {ckpt_num_classes} 分类")
        
        if ckpt_num_classes != num_classes:
            print(f"警告: 检查点类别数({ckpt_num_classes})与数据类别数({num_classes})不匹配")
            print("使用 strict=False 加载检查点")
            model.load_state_dict(ckpt["model_state"], strict=False)
        else:
            model.load_state_dict(ckpt["model_state"])
            print("检查点加载成功")
    else:
        model.load_state_dict(ckpt["model_state"], strict=False)
        print("使用 strict=False 加载检查点")

    print(f"从 {parameterstest.teacher_weight} 加载检查点 (验证准确率: {ckpt.get('val_acc', 'N/A'):.4f})")

    # 【新增】测量单样本推理延迟（batch=1）
    input_shape = data_arr.shape[1:]  # (C, H, W)
    single_mean_ms, single_std_ms = measure_single_sample_latency(model, input_shape)
    print(f"\n=== 单样本推理延迟 (batch=1) ===")
    print(f"平均耗时: {single_mean_ms:.4f} ms ± {single_std_ms:.4f} ms")

    # 运行测试
    acc, avg_batch_sample_ms, throughput = run_test(
        model, test_loader, class_names, 
        parameterstest.out_dir_txt, parameterstest.out_cm_dir
    )

    # 把单样本延迟追加写入报告
    with open(parameterstest.out_dir_txt, "a") as f:
        f.write(f"\n=== 单样本推理延迟 (batch=1) ===\n")
        f.write(f"平均耗时: {single_mean_ms:.4f} ms\n")
        f.write(f"标准差: {single_std_ms:.4f} ms\n")

    print(f"\n测试完成，准确率: {acc:.4f}")
    return acc

if __name__ == "__main__":
    parameterstest = Parameterstest()
    main(parameterstest)