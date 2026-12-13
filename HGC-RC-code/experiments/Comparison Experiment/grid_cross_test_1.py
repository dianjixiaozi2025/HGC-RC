import teachertrainC0,teachertrainC1,teachertrainC2,teachertrainC3,teachertrainC4,teachertrainC5,teachertrainC6,teachertrainC7,teachertrainC8,teachertrainC9,teachertrainC10,teachertrainC11
import testteacherC0,testteacherC1,testteacherC2,testteacherC3,testteacherC4,testteacherC5,testteacherC6,testteacherC7,testteacherC8,testteacherC9,testteacherC10,testteacherC11
import csv
import os
import numpy as np


# ======================================================
# 函数：运行单个超参数组合（避免顶层执行）
# ======================================================
def test_one_case_c0(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC0.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC0.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC0.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC0.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c1(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC1.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC1.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC1.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC1.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")


def test_one_case_c2(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC2.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC2.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC2.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC2.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")


def test_one_case_c3(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC3.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC3.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC3.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC3.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")


def test_one_case_c4(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC4.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC4.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC4.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC4.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c5(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC5.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC5.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC5.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC5.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c6(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC6.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC6.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC6.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC6.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c7(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC7.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC7.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC7.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC7.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c8(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC8.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC8.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC8.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC8.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c9(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC9.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC9.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC9.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC9.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

def test_one_case_c10(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC10.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC10.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC10.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC10.main(parameterstest)
    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, model_name, dB, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

    


def test_one_case_c11(idx,  data_path, label_path, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei):
    print(f"=== Case {idx} ===")
    # 设置参数py
    paramter_train = teachertrainC11.Parameters()
    paramter_train.data_paths = [data_path]
    paramter_train.label_paths  = [label_path]  
    paramter_train.teacher_weight = teacher_weight
    # 运行一次训练
    teachertrainC11.main(paramter_train)
    # 设置参数py
    parameterstest = testteacherC11.Parameterstest()
    parameterstest.teacher_weight = teacher_weight
    parameterstest.out_dir_txt = out_dir_txt
    parameterstest.out_cm_dir = out_cm_dir
    parameterstest.data_npy = data_npy
    parameterstest.label_npy = label_npy
    # 运行一次测试
    accuracy = testteacherC11.main(parameterstest)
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
    CSV_FILE = "test_cross_recordsc0_mhc.csv"
    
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
    model_name ='c0' 
    dB_range =[-5,-2]#,-2,0,2,5

    data_ranges =[fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_{i}/train/500Hz_1kN/data.npy" for i in dB_range]
    label_ranges =[fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_{i}/train/500Hz_1kN/label.npy" for i in dB_range]
    data_npyss = [fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_{i}/test/500Hz_1kN/data.npy" for i in dB_range]
    label_npys = [fr"E:/machinelearning/code/net1/paper1net/makedata3pdt/politecnico_data/snr_{i}/test/500Hz_1kN/label.npy" for i in dB_range]
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    idx = 0

    # =============================== 
    #  固定步长 Grid Search
    # ===============================
    casei=0
    model_name ='c0' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c0(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    '''
    
    casei=0
    model_name ='c9' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c9(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    model_name ='c10' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c10(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    casei=0
    model_name ='c11' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c11(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    

    casei=0
    model_name ='c1' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c1(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    casei=0
    model_name ='c2' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c2(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    casei=0
    model_name ='c3' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c3(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    casei=0
    model_name ='c4' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c4(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    casei=0
    model_name ='c5' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c5(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    
    casei=0
    model_name ='c6' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c6(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
        
    casei=0
    model_name ='c7' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c7(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1
    
    casei=0
    model_name ='c8' 
    out_dir_txts = [f"checkpoints_cross_train/cm_report_{model_name}_{i}db.txt"for i in dB_range]
    out_cm_dirs = [f"checkpoints_cross_train/cm_matrix_{model_name}_{i}db.png" for i in dB_range]
    teacher_weights = [f"checkpoints_cross_train/best_{model_name}_{i}dB.pth" for i in dB_range]
    for data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight ,dB in zip(data_ranges, label_ranges, out_dir_txts, out_cm_dirs, data_npyss, label_npys, teacher_weights, dB_range):
        test_one_case_c8(idx, data_range, label_range, out_dir_txt, out_cm_dir, data_npy, label_npy, teacher_weight, dB, casei)
        print(f" {data_range}\n {label_range}\n {out_dir_txt}\n {out_cm_dir}\n {data_npy}\n {label_npy}\n {teacher_weight}\n ")
        casei+=1
        idx += 1'''
    # ===============================
    #   输出最优结果
    # ===============================
    print("\n=完成=")
    