# run_transfer.py
# 预训练 + 微调迁移实验，全部使用模块名.类名方式调用

import os
import csv
import teachertrainC8 as teachertrainC0
import testteacherC8 as testteacherC0

# --------------------- 配置 ---------------------
CSV_FILE = "finetune_transfer_records_8_3.csv"
model_name = "c8"
source_hp_range = [0, 1, 2, 3]
target_hp_range = [0, 1, 2, 3]

# 数据路径（请务必修改为您的实际路径）
data_ranges = [
    fr"E:/machinelearning/code/net1/paper1net/CCSILD9/predatacwru/data_snrno_noise{hp}.npy"
    for hp in source_hp_range
]
label_ranges = [
    fr"E:/machinelearning/code/net1/paper1net/CCSILD9/predatacwru/label_snrno_noise{hp}.npy"
    for hp in source_hp_range
]
test_data_ranges = [
    fr"E:/machinelearning/code/net1/paper1net/CCSILD9/predatacwrutest/data_snrno_noise{hp}.npy"
    for hp in target_hp_range
]
test_label_ranges = [
    fr"E:/machinelearning/code/net1/paper1net/CCSILD9/predatacwrutest/label_snrno_noise{hp}.npy"
    for hp in target_hp_range
]

PRETRAIN_DIR = "pretrain_models"
FINETUNE_DIR = "finetune_models"
os.makedirs(PRETRAIN_DIR, exist_ok=True)
os.makedirs(FINETUNE_DIR, exist_ok=True)

# --------------------- 封装训练函数 ---------------------
def train_one_case_c0(idx, data_path, label_path, teacher_weight,
                      pretrain_weight=None, finetune=False):
    """
    调用 teachertrainC0 模块进行训练。
    - finetune=False：从头训练（预训练），teacher_weight 为保存路径，pretrain_weight=None
    - finetune=True：加载 pretrain_weight 进行微调，teacher_weight 为微调后保存路径
    """
    print(f"=== Case {idx} ===")
    params = teachertrainC0.Parameters()          # 点形式
    params.data_paths = [data_path]
    params.label_paths = [label_path]
    params.teacher_weight = teacher_weight
    params.pretrained_weight = pretrain_weight
    params.finetune = finetune

    # 微调时覆盖超参数（可根据需要调整）
    if finetune:
        #params.finetune_epochs = 3
        params.finetune_lr = 1e-4
        params.freeze_backbone = True      # 冻结特征层，只微调分类头

    teachertrainC0.main(params)

# --------------------- 封装测试函数 ---------------------
def test_one_case_c0(idx, source_hp, target_hp, out_dir_txt, out_cm_dir,
                     data_npy, label_npy, teacher_weight):
    """
    调用 testteacherC0 模块进行测试，返回准确率。
    """
    print(f"=== Case {idx} === source_hp={source_hp}, target_hp={target_hp}")
    params = testteacherC0.Parameterstest()       # 点形式
    params.teacher_weight = teacher_weight
    params.out_dir_txt = out_dir_txt
    params.out_cm_dir = out_cm_dir
    params.data_npy = data_npy
    params.label_npy = label_npy

    accuracy = testteacherC0.main(params)
    return accuracy

# --------------------- 主循环 ---------------------
if __name__ == "__main__":
    # 初始化 CSV
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "model_name", "source_hp", "target_hp", "accuracy"])

    idx = 0
    for source_hp in source_hp_range:
        # ---------- 预训练（如果还没做） ----------
        pretrain_path = os.path.join(PRETRAIN_DIR, f"pretrain_{model_name}_hp{source_hp}.pth")
        if not os.path.exists(pretrain_path):
            print(f"\n========== Pretraining on source HP {source_hp} ==========")
            train_one_case_c0(
                idx=idx,
                data_path=data_ranges[source_hp],
                label_path=label_ranges[source_hp],
                teacher_weight=pretrain_path,
                pretrain_weight=None,
                finetune=False
            )
        else:
            print(f"Pretrained model for HP {source_hp} already exists: {pretrain_path}")

        # ---------- 微调 + 测试每个目标域 ----------
        for target_hp in target_hp_range:
            if target_hp == source_hp:
                continue
            print(f"\n========== Transfer {source_hp} -> {target_hp} ==========")

            finetune_path = os.path.join(FINETUNE_DIR,
                                         f"finetuned_{model_name}_hp{source_hp}_to_{target_hp}.pth")

            # 微调
            print("--- Finetuning on target HP", target_hp, "---")
            train_one_case_c0(
                idx=idx,
                data_path=data_ranges[target_hp],      # 使用目标域训练数据
                label_path=label_ranges[target_hp],
                teacher_weight=finetune_path,
                pretrain_weight=pretrain_path,
                finetune=True
            )

            # 测试
            print("--- Testing on target HP", target_hp, "---")
            out_txt = os.path.join(FINETUNE_DIR,
                                   f"cm_report_{model_name}_{source_hp}_to_{target_hp}.txt")
            out_cm = os.path.join(FINETUNE_DIR,
                                  f"cm_matrix_{model_name}_{source_hp}_to_{target_hp}.png")
            acc = test_one_case_c0(
                idx=idx,
                source_hp=source_hp,
                target_hp=target_hp,
                out_dir_txt=out_txt,
                out_cm_dir=out_cm,
                data_npy=test_data_ranges[target_hp],
                label_npy=test_label_ranges[target_hp],
                teacher_weight=finetune_path
            )
            print(f"Accuracy = {acc:.6f}")

            # 记录到 CSV
            with open(CSV_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([idx, model_name, source_hp, target_hp, acc])
            idx += 1

    print("\nAll transfers completed. Results saved to", CSV_FILE)