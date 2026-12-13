"""
多模型统一推理耗时测量脚本
仅需修改顶部 c_id 即可一键切换对应模型
"""
import importlib
import time
import numpy as np
import torch
import os

# ====================== 核心配置区 ======================
# 只需修改这一个数字即可切换模型：3/4/5/8/9
c_id = 11

# 信噪比后缀、权重目录（所有模型通用）
snr_suffix = "-5dB"
weight_dir = "checkpoints_cross_train"

# C版本 → 对应模型类名 的映射表，新增模型只需在这里加一行
MODEL_CLASS_MAP = {
    3: "MultiChannel_2DCNN_LSTM",
    4: "MultiChannel_2DViT",
    5: "MultiChannel_ResNet18",
    8: "MultiChannel_UNet",
    9: "TF_FC_GNN",
    10: "MultiChannel_2DGAT",
    11: "MultiChannel_2DGCN"
}
# ========================================================

# 校验 c_id 是否在配置中
if c_id not in MODEL_CLASS_MAP:
    raise ValueError(
        f"未配置 c_id={c_id} 的模型类名，"
        f"当前支持: {list(MODEL_CLASS_MAP.keys())}"
    )

model_class_name = MODEL_CLASS_MAP[c_id]

# 1. 动态导入对应模块
module_name = f"testteacherC{c_id}"
try:
    module = importlib.import_module(module_name)
except ModuleNotFoundError:
    raise ModuleNotFoundError(f"未找到 {module_name}.py，请确认文件在同级目录")

# 2. 提取公共组件（所有C版本命名保持一致）
Parameterstest = module.Parameterstest
load_numpy_data = module.load_numpy_data
build_loader = module.build_loader
set_seed = module.set_seed
BATCH_SIZE = module.BATCH_SIZE
device = module.device
SEED = module.SEED

# 3. 动态获取模型类
try:
    ModelClass = getattr(module, model_class_name)
except AttributeError:
    raise AttributeError(f"模块 {module_name} 中不存在模型类 {model_class_name}")

# 4. 自动拼接权重路径（与你的命名规则一致：best_cx_-5dB.pth）
teacher_weight = os.path.join(weight_dir, f"best_c{c_id}_{snr_suffix}.pth")


# --------------------- 计时函数 ---------------------
@torch.no_grad()
def measure_single_sample_latency(model, input_shape, num_warmup=20, num_test=100):
    model.eval()
    dummy_input = torch.randn(1, *input_shape).to(device)

    # 预热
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
            torch.cuda.synchronize()
            time_list.append(starter.elapsed_time(ender))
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


# --------------------- 主流程 ---------------------
def main():
    set_seed(SEED)
    model_tag = f"C{c_id} - {model_class_name}"

    print("=" * 60)
    print(f"当前测试模型: {model_tag}")
    print(f"权重文件: {teacher_weight}")
    print("=" * 60 + "\n")

    # 加载数据
    params = Parameterstest()
    params.teacher_weight = teacher_weight  # 覆盖默认权重
    data_arr, label_arr, label_idx = load_numpy_data(params.data_npy, params.label_npy)
    num_classes = label_arr.shape[1]
    in_channels = data_arr.shape[1]
    test_loader = build_loader(data_arr, label_idx)

    # 加载模型与权重
    model = ModelClass(in_channels=in_channels, num_classes=num_classes).to(device)
    ckpt = torch.load(params.teacher_weight, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    print("模型权重加载完成\n")

    # 1. 单样本推理延迟
    input_shape = data_arr.shape[1:]
    single_mean_ms, single_std_ms = measure_single_sample_latency(model, input_shape)
    print(f"=== {model_tag} 单样本推理延迟 (batch=1) ===")
    print(f"平均耗时: {single_mean_ms:.4f} ms ± {single_std_ms:.4f} ms\n")
    '''
    # 2. 批量推理性能
    total_time_s, avg_sample_ms, throughput, total_samples = measure_batch_inference(model, test_loader)
    print(f"=== {model_tag} 批量推理性能 (batch={BATCH_SIZE}) ===")
    print(f"总样本数: {total_samples}")
    print(f"纯推理总耗时: {total_time_s:.4f} s")
    print(f"平均单样本耗时: {avg_sample_ms:.4f} ms")
    print(f"推理吞吐量: {throughput:.2f} samples/s")
    '''
    # 可选：调用原模块完整测试（含精度、混淆矩阵）
    # accuracy = module.main(params)
    # print(f"\n完整测试准确率: {accuracy:.4f}")


if __name__ == "__main__":
    main()