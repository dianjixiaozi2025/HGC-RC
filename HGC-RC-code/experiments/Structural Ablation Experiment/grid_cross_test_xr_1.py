import cross_test_X1,cross_test_X2,cross_test_X3,cross_test_X4,cross_test_X5,cross_test_X6,cross_test_X7,cross_test_0_HC,cross_test_0_RES
import cross_train_X1,cross_train_X2,cross_train_X3,cross_train_X4,cross_train_X5,cross_train_X6,cross_train_X7,cross_train_0_HC,cross_train_0_RES
import csv
import os
import numpy as np

model_name ='x1' 
# ======================================================
# 函数：运行单个超参数组合（避免顶层执行）
# ======================================================
def test_one_case1(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x1' 
    paramter_train = cross_train_X1.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X1.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X1.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X1.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")
def test_one_case2(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x2' 
    paramter_train = cross_train_X2.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X2.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X2.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X2.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")

def test_one_case3(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x3' 
    paramter_train = cross_train_X3.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X3.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X3.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X3.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")
def test_one_case4(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x4' 
    paramter_train = cross_train_X4.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X4.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X4.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X4.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")
def test_one_case5(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x5' 
    paramter_train = cross_train_X5.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X5.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X5.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X5.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")


def test_one_case6(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x6' 
    paramter_train = cross_train_X6.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X6.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X6.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X6.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")


def test_one_case7(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x7' 
    paramter_train = cross_train_X7.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_X7.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_X7.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_X7.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")

def test_one_case8(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x8' 
    paramter_train = cross_train_0_HC.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_0_HC.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_0_HC.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_0_HC.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")

def test_one_case9(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    model_name ='x9' 
    paramter_train = cross_train_0_RES.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    cross_train_0_RES.main(paramter_train)
    # 设置参数py
    parameterstest = cross_test_0_RES.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = cross_test_0_RES.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])
    print(f"Accuracy = {accuracy:.6f}")
# ===========================================================================
# 主入口（Windows 必须有）
# ===========================================================================
if __name__ == "__main__":

    # ================================================
    # 准备 CSV 日志文件
    # ================================================
    CSV_FILE = "test_cross_records_0_HC_RES.csv"
    
    # 若文件不存在，创建表头
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f) 
            writer.writerow(["idx",  "model_name", "dB","accuracy"])

    # ===============================
    # 固定步长搜索范围
    # ===============================
    #alpha=0.00000000001  
    #beta= 0.00000000001 

    dB_range =[-5,-2,0,2,5]#,1,2,3

    data_ranges =[fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata/data_{i}.npy" for i in dB_range]
    label_ranges =[fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata/label_{i}.npy" for i in dB_range]
    out_dir_txts = [f"checkpoints_cross_train.py/cm_report{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train.py/cm_matrix{i}db.png" for i in dB_range]
    data_npyss = [fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/data_{i}.npy" for i in dB_range]
    label_npys = [fr"E:\machinelearning\code\net1\paper1net\CCSILD7\predata0/label_{i}.npy" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]

    idx = 0

    # ===============================
    #  固定步长 Grid Search
    # ===============================
    '''
    model_name ='x1' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case1(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
   
    model_name ='x2' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case2(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1

    model_name ='x3' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case3(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
    model_name ='x4' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case4(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    
    idx += 1
    model_name ='x5' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case5(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
    
    model_name ='x6' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case6(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
    
    model_name ='x7' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case7(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1''' 
    '''
    model_name ='x8' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case8(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
    '''
    model_name ='x9' 
    teacher_weights = [f"checkpoints_cross_train.py/best_{model_name}_{i}dB.pth" for i in dB_range]
    casei=0
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case9(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n ")
        casei+=1
    idx += 1
   
    # ===============================
    #   输出最优结果
    # ===============================
    print("\n=完成=")
