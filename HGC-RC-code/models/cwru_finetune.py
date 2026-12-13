"""模型来自 experiments/transfer/CCSILD9_5/CrossSenseteacher.py。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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
