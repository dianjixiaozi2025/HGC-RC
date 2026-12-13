import traindistllsingleSensestudent
import csv
import os
import numpy as np


# ======================================================
# 函数：运行单个超参数组合（避免顶层执行）
# ======================================================
def run_one_case(idx, alpha, beta, gamma, temperature, CSV_FILE,
                 best_value, best_params_list):

    print(f"=== Case {idx} ===")
    print(f"alpha={alpha}, beta={beta}, gamma={gamma}, temperature={temperature}")

    # 设置参数
    args = traindistllsingleSensestudent.Args()
    args.alpha = float(alpha)
    args.beta = float(beta)
    args.gamma = float(gamma)
    args.temperature = float(temperature)

    # 运行一次训练
    accuracy = traindistllsingleSensestudent.main(args)

    # 写入 CSV
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([idx, alpha, beta, gamma, temperature, accuracy])

    print(f"Accuracy = {accuracy:.6f}")

    # 更新最优值
    if accuracy > best_value:
        best_value = accuracy
        best_params_list = [{
            "alpha": float(alpha),
            "beta": float(beta),
            "gamma": float(gamma),
            "temperature": float(temperature)
        }]
    elif abs(accuracy - best_value) < 1e-12:
        best_params_list.append({
            "alpha": float(alpha),
            "beta": float(beta),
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
    CSV_FILE = "grid_search_records.csv"

    # 若文件不存在，创建表头
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["idx", "alpha", "beta", "gamma", "temperature", "accuracy"])

    # ===============================
    # 固定步长搜索范围（可调）
    # ===============================
    alpha_range = np.arange(1830.0, 1831.0, 0.5)
    beta_range = np.arange(1.6, 1.7, 0.01)
    gamma_range = np.arange(1.3, 1.4, 0.01)
    temperature_range = np.arange(19.0, 19.2, 0.1)

    # 最优结果
    best_value = -float("inf")
    best_params_list = []

    idx = 0

    # ===============================
    #  固定步长 Grid Search
    # ===============================
    for alpha in alpha_range:
        for beta in beta_range:
            for gamma in gamma_range:
                for temperature in temperature_range:

                    best_value, best_params_list = run_one_case(
                        idx, alpha, beta, gamma, temperature,
                        CSV_FILE, best_value, best_params_list
                    )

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
