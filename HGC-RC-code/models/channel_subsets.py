"""模型来自 experiments/channel_subsets/CrossSenseteacher.py。"""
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
    CrossSense + Residual Connection (Res)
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
        res_weight=1.0  # 残差连接的权重，通常设为1.0
    ):
        super().__init__()

        self.res_weight = res_weight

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

        # -------- 残差连接投影层 --------
        # 将CNN特征投影到embed_dim维度
        self.res_proj = nn.Sequential(
            nn.Linear(128 * 8, embed_dim),  # 从1024维投影到embed_dim
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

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
        # 保存原始CNN特征用于残差连接
        tokens_raw = x3.view(B, H, C * W)          # (B, 8, 1024)
        tokens = self.embedding(tokens_raw)        # (B, 8, D)  D=embed_dim=128
        tokens = self.embedding_norm(tokens)
        tokens = self.embedding_dropout(tokens)
        
        # ================= 残差连接 =================
        # 将CNN特征投影到embed_dim维度
        res_features = self.res_proj(tokens_raw)   # (B, 8, D)
        
        # 残差连接: tokens + α * res_features
        tokens = tokens + self.res_weight * res_features

        # -------- Transformer --------
        tokens = self.transformer(tokens)

        # -------- 分类 --------
        x = tokens.mean(dim=1)
        out = self.head(x)

        return torch.clamp(out, -20, 20)
