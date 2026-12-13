"""
外部调用 test_teacher.py 组件测量推理耗时
不修改原 test_teacher.py 任何代码
"""
import time
import numpy as np
import torch

# 直接导入原测试程序的所有核心组件
from testteacherC0 import (
    Parameterstest,
    load_numpy_data,
    build_loader,
    CrossSense,
    set_seed,
    BATCH_SIZE,
    device,
    SEED
)


@torch.no_grad()
def measure_single_sample_latency(model, input_shape, num_warmup=20, num_test=100):
    """测量单样本（batch=1）的推理延迟，含GPU同步与预热"""
    model.eval()
    dummy_input = torch.randn(1, *input_shape).to(device)

    # 预热：消除显存分配、算子初始化的一次性开销
    for _ in range(num_warmup):
        _ = model(dummy_input)

    time_list = []
    if device.type == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        for _ in range(num_test):
            starter.record()
            _ = model(dummy_input)
            ender.record()
            torch.cuda.synchronize()  # 等待GPU计算完成
            time_list.append(starter.elapsed_time(ender))  # 单位：ms
    else:
        for _ in range(num_test):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            t1 = time.perf_counter()
            time_list.append((t1 - t0) * 1000)

    time_arr = np.array(time_list)
    return np.mean(time_arr), np.std(time_arr)


@torch.no_grad()
def measure_batch_inference(model, loader):
    """测量整个测试集的纯模型推理耗时（不含数据加载、后处理、绘图写文件）"""
    model.eval()
    total_infer_time = 0.0
    total_samples = 0

    for imgs, _ in loader:
        imgs = imgs.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            _ = model(imgs)
            ender.record()
            torch.cuda.synchronize()
            batch_time_s = starter.elapsed_time(ender) / 1000
        else:
            t_start = time.perf_counter()
            _ = model(imgs)
            t_end = time.perf_counter()
            batch_time_s = t_end - t_start

        total_infer_time += batch_time_s
        total_samples += imgs.size(0)

    avg_sample_ms = (total_infer_time / total_samples) * 1000
    throughput = total_samples / total_infer_time
    return total_infer_time, avg_sample_ms, throughput, total_samples


def main():
    params = Parameterstest()
    set_seed(SEED)

    print("=== 加载数据与模型===")
    data_arr, label_arr, label_idx = load_numpy_data(params.data_npy, params.label_npy)
    num_classes = label_arr.shape[1]
    in_channels = data_arr.shape[1]

    test_loader = build_loader(data_arr, label_idx)

    # 加载模型与权重，逻辑与原程序完全一致
    model = CrossSense(in_channels=in_channels, num_classes=num_classes).to(device)
    ckpt = torch.load(params.teacher_weight, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    print("模型权重加载完成\n")

    # 1. 单样本推理延迟（最贴合"一个样本推理用时"的指标）
    input_shape = data_arr.shape[1:]
    single_mean_ms, single_std_ms = measure_single_sample_latency(model, input_shape)
    print("=== 单样本推理延迟 (batch=1) ===")
    print(f"平均耗时: {single_mean_ms:.4f} ms ± {single_std_ms:.4f} ms\n")
    
    # 2. 批量推理性能
    total_time_s, avg_sample_ms, throughput, total_samples = measure_batch_inference(model, test_loader)
    print(f"=== 批量推理性能 (batch={BATCH_SIZE}) ===")
    print(f"总样本数: {total_samples}")
    print(f"纯推理总耗时: {total_time_s:.4f} s")
    print(f"平均单样本耗时: {avg_sample_ms:.4f} ms")
    print(f"推理吞吐量: {throughput:.2f} samples/s")
    ''''''

if __name__ == "__main__":
    main()