import traindistllsingleSensestudent_only_softkdn2
import csv
import os
import numpy as np


# ======================================================
# 函数：运行单个超参数组合（避免顶层执行）
# ======================================================
def run_one_case(idx, gamma, temperature, CHANNEL, CSV_FILE, 
                 best_value, best_params_list):


    print(f"=== Case {idx} ===")
    print(f"CHANNEL={CHANNEL}, gamma={gamma}, temperature={temperature}")

    # 设置参数py
    args = traindistllsingleSensestudent_only_softkdn2.Args()
    args.gamma = float(gamma)
    args.temperature = float(temperature)
    args.CHANNEL =int(CHANNEL)
    # 运行一次训练
    accuracy = traindistllsingleSensestudent_only_softkdn2.main(args)

    # 写入 CSV（alpha、beta 固定写 0）
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, CHANNEL, gamma, temperature, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

    # 更新最优值
    if accuracy > best_value:
        best_value = accuracy
        best_params_list = [{
            "CHANNEL": int(CHANNEL),
            "gamma": float(gamma),
            "temperature": float(temperature)
        }]
    elif abs(accuracy - best_value) < 1e-12:
        best_params_list.append({
            "CHANNEL": int(CHANNEL),            
            "gamma": float(gamma),
            "temperature": float(temperature)
        })

    return best_value, best_params_list



# ===========================================================================
# 主入口（Windows 必须有）
# ===========================================================================
if __name__ == "__main__":

    # ================================================
    # 准备 CSV 日志文件
    # ================================================
    CSV_FILE = "grid_search_records_gamma_temperature_c0_2.csv"

    # 若文件不存在，创建表头
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f) 
            writer.writerow(["idx", "CHANNEL", "gamma", "temperature", "accuracy"])

    # ===============================
    # 固定步长搜索范围
    # ===============================
    #alpha=0.00000000001  
    #beta= 0.00000000001 
    CHANNEL_range =[0,1,2,3]
    gamma_range =[ 0.2, 0.5, 0.9,1.0]#[0]#n,1.998p.arange(1.997, 1.999, 0.001)
    temperature_range =[ 0.2,0.5,0.8,1,2,5,10,40,100]#[ 0.2]#np.arange(  0.702, 1,1.4 ,1.4)

    # 最优结果
    best_value = -float("inf")
    best_params_list = []

    idx = 0

    # ===============================
    #  固定步长 Grid Search
    # ===============================
    for CHANNEL in CHANNEL_range:
        for gamma in gamma_range:
            for temperature in temperature_range:
                best_value, best_params_list = run_one_case(
                    idx, gamma, temperature, CHANNEL,
                    CSV_FILE, best_value, best_params_list)
                idx += 1

    # ===============================
    #   输出最优结果
    # ===============================
    print("\n==========================")
    print("Grid Search 最优超参数：", best_params_list[0])
    print("对应最优准确率：", best_value)
    print("==========================\n")

    print(f"所有达到最优的参数组合 ({len(best_params_list)} 组):")
    for i, params in enumerate(best_params_list):
        print(f"  #{i+1}: {params}")
