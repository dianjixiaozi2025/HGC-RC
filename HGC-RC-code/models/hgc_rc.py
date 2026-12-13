"""模型定义取自 experiments/CCSILD10PDT/CrossSenseteacher.py。"""
import torch.nn.functional as F
import torch
import torch.nn as nn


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
    def extract_feature(self, x):

        # -------- 输入归一化 --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        B, C, H, W = x3.shape

        # -------- Transformer token --------
        tokens = x3.view(B, H, C * W)
        tokens = self.embedding(tokens)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # ================= mHC 超连接 =================
        z_l2 = F.adaptive_avg_pool2d(x2, 1).squeeze(-1).squeeze(-1)
        z_l2 = self.mhc_proj_l2(z_l2)

        z_l3 = F.adaptive_avg_pool2d(x3, 1).squeeze(-1).squeeze(-1)
        z_l3 = self.mhc_proj_l3(z_l3)

        z_mhc = 0.5 * (z_l2 + z_l3)

        tokens = tokens + self.mhc_weight * z_mhc.unsqueeze(1)

        # -------- Transformer --------
        tokens = self.transformer(tokens)

        #  最终隐层表示
        feature = tokens.mean(dim=1)

        return feature
