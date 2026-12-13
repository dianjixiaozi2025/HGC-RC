"""模型来自 experiments/CCSILD7_4/comparisonmodels.py。"""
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


class CrossSense_L2mHC(nn.Module):
    def __init__(self, in_channels=4, num_classes=4,
                 embed_dim=128, depth=2, num_heads=4,
                 dropout=0.1, mhc_weight=0.3):
        super().__init__()
        self.mhc_weight = mhc_weight

        # CNN
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(), nn.Dropout(dropout), nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(), nn.Dropout(dropout), nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.mhc_proj_l2 = nn.Linear(64, embed_dim)

        self.transformer = MultiHeadChannelTransformer(
            embed_dim, num_heads, 256, depth, dropout
        )

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = (x - x.mean(dim=[2,3], keepdim=True)) / \
            (x.std(dim=[2,3], keepdim=True) + 1e-6)

        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        B, C, H, W = x3.shape
        tokens = x3.view(B, H, C * W)
        tokens = self.embedding_dropout(
            self.embedding_norm(self.embedding(tokens))
        )

        z_l2 = F.adaptive_avg_pool2d(x2, 1).squeeze(-1).squeeze(-1)
        z_l2 = self.mhc_proj_l2(z_l2)
        tokens = tokens + self.mhc_weight * z_l2.unsqueeze(1)

        tokens = self.transformer(tokens)
        return torch.clamp(self.head(tokens.mean(1)), -20, 20)


class CrossSense_L3mHC(nn.Module):
    """
    CrossSense with ONLY L3 mHC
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

        # -------- Transformer embedding --------
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # -------- ONLY L3 mHC projection --------
        self.mhc_proj_l3 = nn.Linear(128, embed_dim)

        # -------- Transformer --------
        self.transformer = MultiHeadChannelTransformer(
            embed_dim,
            num_heads,
            ff_dim=256,
            depth=depth,
            dropout=dropout
        )

        # -------- Classification head --------
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # -------- Input normalization --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)   # (B, 128, 8, 8)

        # -------- Transformer tokens --------
        B, C, H, W = x3.shape
        tokens = x3.view(B, H, C * W)              # (B, 8, 128*8)
        tokens = self.embedding(tokens)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # ================= ONLY L3 mHC =================
        z_l3 = F.adaptive_avg_pool2d(x3, 1).squeeze(-1).squeeze(-1)  # (B, 128)
        z_l3 = self.mhc_proj_l3(z_l3)                                # (B, D)

        tokens = tokens + self.mhc_weight * z_l3.unsqueeze(1)

        # -------- Transformer --------
        tokens = self.transformer(tokens)

        # -------- Classification --------
        out = self.head(tokens.mean(dim=1))
        return torch.clamp(out, -20, 20)


class CrossSense_L2L3mHC(nn.Module):
    """
    CrossSense with L2 + L3 hierarchical mHC
    (Fully expanded version, no ellipsis)
    """
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        embed_dim=128,
        depth=2,
        num_heads=4,
        dropout=0.1,
        mhc_weight=1.0
    ):
        super().__init__()

        self.mhc_weight = mhc_weight

        # -------- CNN Backbone --------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        # -------- Transformer embedding --------
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # -------- mHC projection layers --------
        self.mhc_proj_l2 = nn.Linear(64, embed_dim)
        self.mhc_proj_l3 = nn.Linear(128, embed_dim)

        # -------- Transformer --------
        self.transformer = MultiHeadChannelTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=256,
            depth=depth,
            dropout=dropout
        )

        # -------- Classification head --------
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # -------- Input normalization --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x1 = self.conv1(x)   # (B, 32, H/2, W/2)
        x2 = self.conv2(x1)  # (B, 64, H/4, W/4)
        x3 = self.conv3(x2)  # (B, 128, 8, 8)

        # -------- Transformer tokens --------
        B, C, H, W = x3.shape
        tokens = x3.view(B, H, C * W)             # (B, 8, 128*8)
        tokens = self.embedding(tokens)           # (B, 8, D)
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)

        # ================= L2 + L3 mHC =================
        # L2 manifold
        z_l2 = F.adaptive_avg_pool2d(x2, 1).squeeze(-1).squeeze(-1)  # (B, 64)
        z_l2 = self.mhc_proj_l2(z_l2)                                # (B, D)

        # L3 manifold
        z_l3 = F.adaptive_avg_pool2d(x3, 1).squeeze(-1).squeeze(-1)  # (B, 128)
        z_l3 = self.mhc_proj_l3(z_l3)                                # (B, D)

        # Hierarchical fusion
        z_mhc = 0.5 * (z_l2 + z_l3)

        # Hyper-connection injection
        if self.mhc_weight > 0:
            tokens = tokens + self.mhc_weight * z_mhc.unsqueeze(1)

        # -------- Transformer --------
        tokens = self.transformer(tokens)

        # -------- Classification --------
        out = self.head(tokens.mean(dim=1))
        return torch.clamp(out, -20, 20)


class CrossSense_NoMHC(CrossSense_L2L3mHC):
    def __init__(self, **kwargs):
        super().__init__(mhc_weight=0.0, **kwargs)


class CrossSense_MHC03(CrossSense_L2L3mHC):
    def __init__(self, **kwargs):
        super().__init__(mhc_weight=0.3, **kwargs)


class CNNOnly(nn.Module):
    """
    CNN-only baseline for ablation study
    (Backbone same as CrossSense, no Transformer, no mHC)
    """
    def __init__(self, in_channels=4, num_classes=4, dropout=0.1):
        super().__init__()

        # -------- CNN Backbone --------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((1, 1))  # 全局池化到 1x1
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
        # -------- Input normalization --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN forward --------
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)  # (B, 128, 1, 1)

        x = x.view(x.size(0), -1)  # flatten (B, 128)
        out = self.head(x)

        return torch.clamp(out, -20, 20)
