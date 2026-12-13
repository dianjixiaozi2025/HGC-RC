import os
import random
import numpy as np
from datetime import datetime
import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.optim as optim

# ---------------------------
# 配置部分
# ---------------------------
DATA_NPY = "predata/data_0.npy"
LABEL_NPY = "predata/label_0.npy"
TEACHER_WEIGHT = "checkpoints/best_teacher.pth"  # 你训练好的教师模型权重路径
OUT_DIR = "checkpoints_distill"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
VALID_RATIO = 0.15
ALPHA = 0.5       # 蒸馏权重（student和teacher损失的比例）
TEMPERATURE = 4.0 # soft target温度

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------
# 随机种子
# ---------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(SEED)


# ---------------------------
# 模型定义（教师与学生）CrossSense
# ---------------------------


class MultiHeadChannelTransformer(nn.Module):
    """多头跨通道自注意力 Transformer（改进版：增加 LayerNorm & Dropout）"""
    def __init__(self, embed_dim=128, num_heads=4, ff_dim=256, depth=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: (B, seq_len, embed_dim)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x

class CrossSense(nn.Module):
    """
    CrossSense + Hierarchical Manifold-Constrained Hyper-Connection (mHC)
    不修改 MultiHeadChannelTransformer
    """
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        embed_dim=128,
        depth=2,
        num_heads=4,
        dropout=0.1,
        mhc_weight=0.3
    ):
        super().__init__()

        self.mhc_weight = mhc_weight

        # -------- CNN Backbone（拆开以便取中间层）--------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        # -------- Transformer embedding --------
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # -------- mHC 投影层（层级超连接）--------
        self.mhc_proj_l2 = nn.Linear(64, embed_dim)
        self.mhc_proj_l3 = nn.Linear(128, embed_dim)

        # -------- Transformer --------
        self.transformer = MultiHeadChannelTransformer(
            embed_dim,
            num_heads,
            ff_dim=256,
            depth=depth,
            dropout=dropout
        )

        # -------- 分类头 --------
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # -------- 输入归一化 --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x1 = self.conv1(x)        # (B, 32, H/2, W/2)
        x2 = self.conv2(x1)       # (B, 64, H/4, W/4)
        x3 = self.conv3(x2)       # (B, 128, 8, 8)

        B, C, H, W = x3.shape

        # -------- Transformer token --------
        tokens = x3.view(B, H, C * W)          # (B, 8, 128*8)
        tokens = self.embedding(tokens)        # (B, 8, D)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # ================= mHC 超连接 =================
        # CNN 中层流形
        z_l2 = F.adaptive_avg_pool2d(x2, 1).squeeze(-1).squeeze(-1)  # (B, 64)
        z_l2 = self.mhc_proj_l2(z_l2)                                # (B, D)

        # CNN 高层流形
        z_l3 = F.adaptive_avg_pool2d(x3, 1).squeeze(-1).squeeze(-1)  # (B, 128)
        z_l3 = self.mhc_proj_l3(z_l3)                                # (B, D)

        # 融合成层级流形锚点
        z_mhc = 0.5 * (z_l2 + z_l3)                                  # (B, D)

        # Manifold-aware Hyper-Connection（广播注入）
        tokens = tokens + self.mhc_weight * z_mhc.unsqueeze(1)

        # -------- Transformer --------
        tokens = self.transformer(tokens)

        # -------- 分类 --------
        x = tokens.mean(dim=1)
        out = self.head(x)

        return torch.clamp(out, -20, 20)

class SingleSense(nn.Module):
    """
    SingleSense + Hierarchical Manifold-Constrained Hyper-Connection (mHC)
    不修改 MultiHeadChannelTransformer
    """
    def __init__(
        self,
        in_channels=1,
        num_classes=4,
        embed_dim=128,
        depth=2,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        # ================= CNN backbone（拆成 stage） =================
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, 1, 1),
            nn.GroupNorm(4, 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, 1, 1),
            nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.GroupNorm(16, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        # ================= CNN → Transformer embedding =================
        self.embedding = nn.Linear(32 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # ================= Transformer =================
        self.transformer = MultiHeadChannelTransformer(
            embed_dim,
            num_heads,
            ff_dim=256,
            depth=depth,
            dropout=dropout
        )

        # ================= Hierarchical mHC projections =================
        self.proj_s1 = nn.Linear(8, embed_dim)
        self.proj_s2 = nn.Linear(16, embed_dim)
        self.proj_s3 = nn.Linear(32, embed_dim)

        # ================= Classification head =================
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_features=False):
        """
        return_features=True:
            返回 (logits, transformer_feature, (f1, f2, f3))
        """

        # ================= 输入归一化 =================
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # ================= CNN stages =================
        s1 = self.conv1(x)    # (B, 8, H/2, W/2)
        s2 = self.conv2(s1)   # (B, 16, H/4, W/4)
        s3 = self.conv3(s2)   # (B, 32, 8, 8)

        # ================= CNN 流形锚点（GAP） =================
        f1 = s1.mean(dim=[2, 3])   # (B, 8)
        f2 = s2.mean(dim=[2, 3])   # (B, 16)
        f3 = s3.mean(dim=[2, 3])   # (B, 32)

        # ================= Transformer tokens =================
        B, C, H, W = s3.shape
        tokens = s3.view(B, H, C * W)      # (B, 8, 256)
        tokens = self.embedding(tokens)    # (B, 8, embed_dim)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # ================= Transformer =================
        tokens = self.transformer(tokens)
        f_tr = tokens.mean(dim=1)           # (B, embed_dim)

        # ================= 分类 =================
        logits = self.head(f_tr)
        logits = torch.clamp(logits, -20, 20)

        if return_features:
            return logits, f_tr, (f1, f2, f3)

        return logits


# -----------HC连接----------------
class CrossSense_HC(nn.Module):
    """
    CrossSense + Hyper-Connection (HC)
    不包含流形约束，仅多层特征超连接
    """
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        embed_dim=128,
        depth=2,
        num_heads=4,
        dropout=0.1,
        hc_weight=1.0
    ):
        super().__init__()

        self.hc_weight = hc_weight

        # -------- CNN Backbone --------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        # -------- Token embedding --------
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # -------- HC projections --------
        self.hc_proj2 = nn.Sequential(
            nn.Linear(64 * 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

        self.hc_proj3 = nn.Sequential(
            nn.Linear(128 * 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

        # -------- Transformer --------
        self.transformer = MultiHeadChannelTransformer(
            embed_dim, num_heads, 256, depth, dropout
        )

        # -------- Head --------
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        B, C, H, W = x3.shape

        # -------- tokens from conv3 --------
        t3 = x3.view(B, H, C * W)
        tokens = self.embedding(t3)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # -------- HC from conv2 --------
        x2_pool = nn.functional.adaptive_avg_pool2d(x2, (8, 8))
        t2 = x2_pool.view(B, H, -1)

        hc_feat = self.hc_proj2(t2) + self.hc_proj3(t3)

        # -------- Hyper-Connection --------
        tokens = tokens + self.hc_weight * hc_feat

        tokens = self.transformer(tokens)

        out = self.head(tokens.mean(dim=1))
        return torch.clamp(out, -20, 20)


#残差连接
class CrossSense_Res(nn.Module):
    """
    CrossSense + Residual Connection (Baseline)
    """
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        embed_dim=128,
        depth=2,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

        self.transformer = MultiHeadChannelTransformer(
            embed_dim, num_heads, 256, depth, dropout
        )

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        B, C, H, W = x3.shape
        tokens_raw = x3.view(B, H, C * W)

        tokens = self.embedding(tokens_raw)
        tokens = self.norm(tokens)

        # -------- Residual --------
        tokens = tokens + tokens.detach()

        tokens = self.transformer(tokens)
        out = self.head(tokens.mean(dim=1))
        return out




class CrossSense_without_mHC(nn.Module):
    """CrossSense 原始 CNN + 改进的多头跨通道自注意力 Transformer"""
    def __init__(self, in_channels=4, num_classes=4, embed_dim=1024, depth=2, num_heads=4, dropout=0.1):
        super().__init__()
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),#in_channels输入通道数out_channels输出通道数32，卷积输出生成 32 个特征通道kernel_size	卷积核大小3×3 的卷积核stride步幅1卷积核在 H、W 方向每次移动 1 个像素 padding填充1，在输入边缘每边补 1 个像素，保证输出 H、W 与输入 H、W 相同
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        # 将 CNN 输出投影到 Transformer embedding
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # 多头跨通道自注意力 Transformer
        self.transformer = MultiHeadChannelTransformer(embed_dim, num_heads, ff_dim=2560, depth=depth, dropout=dropout)
        
        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 输入归一化
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)
        x = self.cnn(x)           # (B, 128, 8, 8)
        B, C, H, W = x.shape
        # Flatten 空间维度 -> 序列
        x = x.view(B, H, C*W)     # (B, seq_len=H, embed_dim_input=C*W)
        x = self.embedding(x)     # (B, seq_len, embed_dim)
        x = self.embedding_norm(x)
        x = self.embedding_dropout(x)
        x = self.transformer(x)   # 多头自注意力
        x = x.mean(dim=1)         # 全局平均池化
        out = self.head(x)
        return torch.clamp(out, -20, 20)


class CNNOnly(nn.Module):
    """
    CNN-only baseline for ablation study
    (Same backbone as CrossSense, without Transformer and mHC)
    """
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        dropout=0.1
    ):
        super().__init__()

        # -------- CNN Backbone (same as CrossSense) --------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # -------- Classification Head --------
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # -------- Input normalization (same as CrossSense) --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)            # (B, 128, 1, 1)

        x = x.view(x.size(0), -1)    # (B, 128)
        out = self.head(x)

        return torch.clamp(out, -20, 20)




class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, ff_dim=256, dropout=0.1, depth=2):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True
            )
            for _ in range(depth)
        ])
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
class StudentNet(nn.Module):
    """学生模型: 单通道输入，其他结构与CrossSense相同"""
    def __init__(self, in_channels=1, num_classes=4, embed_dim=128, depth=2, num_heads=4):
        super().__init__()
        # CNN 特征提取 backbone
        self.cnn = nn.Sequential(
            # 第一个卷积块：空间维度减半，通道数扩展到32
            # 输入: (B, in_channels, 224, 224)
            nn.Conv2d(in_channels, 32, 3, 1, 1),    # (B, 32, 224, 224) 3x3卷积，stride=1，padding=1 保持尺寸
            nn.GroupNorm(4, 32),                     # 4 组归一化，每组 8 通道
            nn.GELU(),                               # 非线性激活
            nn.MaxPool2d(2, 2),                      # (B, 32, 112, 112) 2x2 最大池化，步长2
            # 第二个卷积块：进一步减半，通道数扩展到64
            # 输入: (B, 32, 112, 112)
            nn.Conv2d(32, 64, 3, 1, 1),              # (B, 64, 112, 112) 3x3卷积
            nn.GroupNorm(8, 64),                     # 8 组归一化，每组 8 通道
            nn.GELU(),                               # 非线性激活
            nn.MaxPool2d(2, 2),                      # (B, 64, 56, 56) 2x2 最大池化
            # 第三个卷积块：通道数扩展到128，统一空间维度到8x8
            # 输入: (B, 64, 56, 56)
            nn.Conv2d(64, 128, 3, 1, 1),             # (B, 128, 56, 56) 3x3卷积
            nn.GroupNorm(8, 128),                    # 8 组归一化，每组 16 通道
            nn.GELU(),                               # 非线性激活
            nn.AdaptiveAvgPool2d((8, 8))             # (B, 128, 8, 8) 自适应平均池化到固定大小
            # 输出: (B, 128, 8, 8) -> 展平后 (B, 8, 128*8) 用于后续 Transformer 处理
        )
        # 将 CNN 输出投影到 Transformer 的 embedding 维度
        # 说明：经过 self.cnn 后张量形状为 (B, C, H, W) = (B, 128, 8, 8)，
        # 代码中接下来会执行 x = x.view(B, H, -1)，序列长度为 H=8，每个序列项的特征维为 C*W = 128*8 = 1024。
        # embedding 层将长度为1024的向量线性映射到 embed_dim（例如128），形成 Transformer 所需的序列表示 (B, seq_len=8, embed_dim)。
        self.embedding = nn.Linear(128 * 8, embed_dim)
        # Transformer 编码器：接受 (B, seq_len=8, embed_dim) 的输入并输出同样形状的张量
        # 参数说明：embed_dim - 每个 token 的隐藏维；num_heads - 多头注意力头数；
        # ff_dim - feed-forward 层维度；depth 控制编码器层数；dropout 控制 dropout 比率
        self.transformer = TransformerEncoder(embed_dim, num_heads, ff_dim=256, depth=depth, dropout=0.1)
        # 分类头：先做 LayerNorm，再通过一个小型 MLP 产生最终类别 logits
        # 细节：输入到 head 的张量形状为 (B, embed_dim)（因为之后会用 x.mean(dim=1) 池化序列）
        # - LayerNorm 保证不同通道尺度一致；随后一个线性层降维到128并激活，再 drop-out；
        # - 最后映射到 num_classes 得到 logits
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),                    # 对 embed_dim 维度做归一化
            nn.Linear(embed_dim, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes)                 # 输出 (B, num_classes)
        )

    def forward(self, x):
        # 标准化输入
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        x = self.cnn(x)
        B, C, H, W = x.shape
        x = x.view(B, H, -1)              # 展平 (B, 8, 128*8)
        x = self.embedding(x)             # (B, 8, embed_dim)
        x = self.transformer(x)           # (B, 8, embed_dim)
        x = x.mean(dim=1)                 # 池化得到 (B, embed_dim)
        out = self.head(x)                # (B, num_classes)
        return torch.clamp(out, -20, 20)





class MultiHeadChannelTransformer1(nn.Module):
    """多头跨通道自注意力 Transformer"""
    def __init__(self, embed_dim=128, num_heads=4, ff_dim=256, depth=2, dropout=0.1, max_seq_len=64):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim))  # 可学习位置编码
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True
            )
            for _ in range(depth)
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, seq_len, embed_dim)
        B, seq_len, _ = x.shape
        x = x + self.pos_embedding[:, :seq_len, :]  # 加上位置编码
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x
class CrossSense1(nn.Module):
    """CrossSense 多尺度 CNN + 跨通道全局 Transformer"""
    def __init__(self, in_channels=3, num_classes=4, embed_dim=128, depth=2, num_heads=4):
        super().__init__()
        # CNN backbone
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool2d(2, 2)
        )  # (B,32,112,112)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2, 2)
        )  # (B,64,56,56)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )  # (B,128,8,8)

        # Transformer embedding
        self.embedding1 = nn.Linear(32, embed_dim)
        self.embedding2 = nn.Linear(64, embed_dim)
        self.embedding3 = nn.Linear(128, embed_dim)

        # 多尺度 Transformer
        self.transformer1 = MultiHeadChannelTransformer1(embed_dim, num_heads, ff_dim=256, depth=depth, dropout=0.1, max_seq_len=112*112)
        self.transformer2 = MultiHeadChannelTransformer1(embed_dim, num_heads, ff_dim=256, depth=depth, dropout=0.1, max_seq_len=56*56)
        self.transformer3 = MultiHeadChannelTransformer1(embed_dim, num_heads, ff_dim=256, depth=depth, dropout=0.1, max_seq_len=8*8)

        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 输入归一化
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)

        # 第一层卷积
        x1 = self.conv1(x)       # (B,32,112,112)
        B, C1, H1, W1 = x1.shape
        x1_seq = x1.permute(0,2,3,1).reshape(B, H1*W1, C1)
        x1_seq = self.embedding1(x1_seq)
        x1_seq = self.transformer1(x1_seq)

        # 第二层卷积
        x2 = self.conv2(x1)      # (B,64,56,56)
        B, C2, H2, W2 = x2.shape
        x2_seq = x2.permute(0,2,3,1).reshape(B, H2*W2, C2)
        x2_seq = self.embedding2(x2_seq)
        x2_seq = self.transformer2(x2_seq)

        # 第三层卷积
        x3 = self.conv3(x2)      # (B,128,8,8)
        B, C3, H3, W3 = x3.shape
        x3_seq = x3.permute(0,2,3,1).reshape(B, H3*W3, C3)
        x3_seq = self.embedding3(x3_seq)
        x3_seq = self.transformer3(x3_seq)

        # 多尺度融合：取最后层全局平均池化
        x_global = x3_seq.mean(dim=1)
        out = self.head(x_global)
        return torch.clamp(out, -20, 20)