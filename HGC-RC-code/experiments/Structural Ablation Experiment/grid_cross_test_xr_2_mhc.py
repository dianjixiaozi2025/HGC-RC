import cross_test_X3_L2L3_grid
import cross_train_X3_L2L3_grid
import csv
import os
import numpy as np

model_name ='x1' 
# ======================================================
# 函数：运行单个超参数组合（避免顶层执行）
# ======================================================


def test_one_case3(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei, mhc_weight):
    print(f"=== Case {idx} ===")
    # 设置参数py

    paramter_train = cross_train_X3_L2L3_grid.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    paramter_train.mhc_weight = mhc_weight
    # 运行一次训练
    cross_train_X3_L2L3_grid.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X3_L2L3_grid.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    parameterstest.mhc_weight = mhc_weight
    # 运行一次测试
    accuracy = cross_test_X3_L2L3_grid.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, mhc_weight, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")

# ===========================================================================
# 主入口（Windows 必须有）
# ===========================================================================
if __name__ == "__main__":

    # ================================================
    # 准备 CSV 日志文件
    # ================================================
    CSV_FILE = "test_cross_records_HC_RES_mhc_weight_2.csv"
    
    # 若文件不存在，创建表头
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f) 
            writer.writerow(["idx",  "mhc_weight", "dB","accuracy"])

    # ===============================
    # 固定步长搜索范围
    # ===============================
    #alpha=0.00000000001  
    #beta= 0.00000000001 
    model_name ='mhc_w' 

    dB_range =[-5]#,1,2,3
    mhc_weight_range =[ 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0]#,1,2,3
    data_ranges =[fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata/data_{i}.npy" for i in dB_range]
    label_ranges =[fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata/label_{i}.npy" for i in dB_range]
    out_dir_txts = [f"checkpoints_cross_train_mhc_grid/cm_report{i}.txt"for i in mhc_weight_range]
    out_cm_dirs = [f"checkpoints_cross_train_mhc_grid/cm_matrix{i}.png" for i in mhc_weight_range]
    data_npyss = [fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/data_{i}.npy" for i in dB_range]
    label_npys = [fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/label_{i}.npy" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train_mhc_grid/best_{model_name}_{i}dB.pth" for i in mhc_weight_range]

    idx = 0
    
    casei=0

    for mhc_weight in mhc_weight_range:
        for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
            test_one_case3(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei, mhc_weight)
            print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
            casei+=1
        idx += 1
   
    # ===============================
    #   输出最优结果
    # ===============================
    print("\n=完成=")
