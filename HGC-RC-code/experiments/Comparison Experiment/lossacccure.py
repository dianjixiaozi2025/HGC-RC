import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ================= 全局样式配置（修复rcParams参数错误） =================
# 设置字体（适配Latex，无Latex也可正常显示）
rcParams['font.family'] = 'Arial'  # 学术论文常用无衬线字体
rcParams['font.size'] = 8          # 子图字体大小（缩小后清晰）
rcParams['axes.linewidth'] = 0.8   # 坐标轴线条粗细
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8
rcParams['lines.linewidth'] = 1.2  # 曲线粗细（缩小后不模糊）
rcParams['lines.markersize'] = 2.5 # 修复：正确的标记点大小参数（原markers.size错误）
rcParams['legend.framealpha'] = 1.0# 图例背景不透明
rcParams['legend.edgecolor'] = 'white' # 图例边框白色
rcParams['grid.linewidth'] = 0.5   # 网格线粗细
rcParams['grid.alpha'] = 0.2       # 网格透明度（不抢焦点）

def plot_paper_style_curve(log_dir, save_path="paper_curve_subplot.png", figsize=(4, 4)):
    """
    论文子图专用：方形双轴曲线，精致化样式，适配缩小显示
    
    Args:
        log_dir (str): TensorBoard日志路径
        save_path (str): 保存路径（建议用.png，分辨率高）
        figsize (tuple): 方形子图尺寸（论文子图常用4x4/5x5英寸）
    """
    # 1. 加载并校验数据
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    
    scalar_tags = event_acc.Tags()['scalars']
    required_tags = ['Loss/Train', 'Loss/Validation', 'Accuracy/Train', 'Accuracy/Validation']
    missing_tags = [tag for tag in required_tags if tag not in scalar_tags]
    if missing_tags:
        raise ValueError(f"日志缺少标签：{missing_tags}")
    
    # 2. 提取数据
    def extract_scalar(tag):
        events = event_acc.Scalars(tag)
        steps = np.array([e.step for e in events])
        values = np.array([e.value for e in events])
        return steps, values
    
    train_loss_steps, train_loss = extract_scalar('Loss/Train')
    val_loss_steps, val_loss = extract_scalar('Loss/Validation')
    train_acc_steps, train_acc = extract_scalar('Accuracy/Train')
    val_acc_steps, val_acc = extract_scalar('Accuracy/Validation')
    
    # 3. 创建方形画布（论文子图尺寸）
    fig, ax1 = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.18, right=0.85, top=0.92, bottom=0.15)  # 精准调整边距，避免文字裁剪
    
    # 4. 左y轴：Loss（学术配色：深蓝色+深绿色）
    ax1.set_xlabel('Epoch', fontweight='medium')
    ax1.set_ylabel('Loss', color='#1f77b4', fontweight='medium')
    # 绘制Loss曲线（加轻微标记，缩小后可区分）
    l1 = ax1.plot(train_loss_steps, train_loss, color='#1f77b4', 
                  label='Train Loss', marker='o', markevery=5)  # 每隔5个epoch标一次点
    l2 = ax1.plot(val_loss_steps, val_loss, color='#2ca02c', 
                  label='Validation Loss', marker='s', markevery=5)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.tick_params(axis='x', direction='in')  # 刻度向内（论文风格）
    ax1.tick_params(axis='y', direction='in')
    ax1.grid(True, linestyle='--')  # 虚线网格（更精致）
    
    # 5. 右y轴：Accuracy（学术配色：深红色+深橙色）
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy (%)', color='#d62728', fontweight='medium')
    # 绘制Accuracy曲线（转百分比）
    l3 = ax2.plot(train_acc_steps, train_acc * 100, color='#d62728', 
                  label='Train Accuracy', marker='^', markevery=5)
    l4 = ax2.plot(val_acc_steps, val_acc * 100, color='#ff7f0e', 
                  label='Validation Accuracy', marker='d', markevery=5)
    ax2.tick_params(axis='y', labelcolor='#d62728')
    ax2.tick_params(axis='y', direction='in')  # 刻度向内
    
    # 6. 精致图例（紧凑、无多余边框）
    lines = l1 + l2 + l3 + l4
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='upper right', bbox_to_anchor=(1.0, 0.95), 
               frameon=True, fancybox=False, shadow=False, ncol=1, columnspacing=0.8)
    
    # 7. 保存为高分辨率图片（论文要求≥300dpi）
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.02)
    # dpi=600：高分辨率，缩小后无锯齿；pad_inches=0.02：最小边距
    print(f"论文级子图已保存至：{os.path.abspath(save_path)}")
    plt.close()  # 关闭画布，避免内存占用

# ================= 主函数调用示例 =================
if __name__ == "__main__":
    # 替换为你的TensorBoard日志文件夹路径（即训练代码中SummaryWriter的log_dir）
    LOG_DIR = "./runs/data.npy_20260321_174028"  # 示例路径，根据实际情况修改
    SAVE_PATH = "training_curves.png"
    
    # 调用绘图函数
    try:
        plot_paper_style_curve(LOG_DIR, SAVE_PATH, figsize=(4, 4))
    except Exception as e:
        print(f"绘图失败：{e}")
        print("请检查：1.日志路径是否正确 2.日志中是否包含所需的Loss/Accuracy标签")