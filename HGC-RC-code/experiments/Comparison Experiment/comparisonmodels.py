import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class MultiChannelCNN(nn.Module):
    """多通道 CNN（CrossSense 对照模型：无 Transformer）"""
    def __init__(self, in_channels=4, num_classes=4, dropout=0.1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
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

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 输入归一化（保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        x = self.cnn(x)
        out = self.head(x)
        return torch.clamp(out, -20, 20)
    def extract_feature(self, x):

           # 输入归一化（与 forward 保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        
        # CNN 特征提取
        x = self.cnn(x)                     # shape: (B, 128, 8, 8)
        x = x.view(x.size(0), -1)           # flatten: (B, 128*8*8)
        
        # 通过 head 的前两层（Linear + GELU），得到 128 维特征
        x = self.head[1](x)                 # Linear(128*8*8, 128)
        x = self.head[2](x)                 # GELU
        return x


class SingleChannelCNN(nn.Module):
    """单通道 CNN（SingleSense 对照模型：无 Transformer）"""
    def __init__(self, in_channels=1, num_classes=4, dropout=0.1):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, 1, 1),     # 原 32 → 8
            nn.GroupNorm(4, 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(8, 16, 3, 1, 1),              # 原 64 → 16
            nn.GroupNorm(8, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, 3, 1, 1),             # 原 128 → 32
            nn.GroupNorm(16, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))           # 与原模型完全一致
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 32),  # 原 128*8*8 → 256，缩减一半
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # 输入归一化（保持一致性）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        x = self.cnn(x)
        out = self.head(x)
        return torch.clamp(out, -20, 20)



class SingleChannel_2DCNN_LSTM(nn.Module):
    """单通道 2D-CNN + LSTM（SingleSense 对照模型）"""
    def __init__(self, in_channels=1, num_classes=4, lstm_hidden=128, lstm_layers=2, dropout=0.001):
        super().__init__()
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 12, 3, 1, 1),
            nn.GroupNorm(4, 12),
            nn.GELU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(12, 24, 3, 1, 1),
            nn.GroupNorm(8, 24),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        # 把 CNN 输出变成序列
        # (B, 64, 8, 8) → (B, 8, 64*8)
        self.projection = nn.Linear(24* 8, lstm_hidden)
        # LSTM
        self.lstm = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout
        )
        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        # 输入归一化
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)
        # CNN
        x = self.cnn(x)              # (B, 64, 8, 8)
        B, C, H, W = x.shape
        # 转成序列
        x = x.view(B, H, C * W)      # (B, H=8, C*W)
        x = self.projection(x)       # (B, 8, hidden)
        # LSTM
        x, _ = self.lstm(x)          # (B, 8, hidden)
        x = x.mean(dim=1)            # 序列平均池化
        out = self.head(x)
        return torch.clamp(out, -20, 20)
class MultiChannel_2DCNN_LSTM(nn.Module):
    """4 通道 2D-CNN + LSTM（MultiSense 扩展 SingleSense 对照模型）"""
    def __init__(self,in_channels=4,num_classes=4,lstm_hidden=128,lstm_layers=2,dropout=0.001):
        super().__init__()
        # ============ CNN Backbon===========
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.MaxPool2d(2, 2),       # 输出: (B, 48, H/2, W/2)
            nn.Conv2d(48, 96, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(12, 96),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8))  # 输出固定到 (B, 96, 8, 8)
        )
        # ============ CNN → 序列投影 ============
        # (B, 96, 8, 8) → (B, 8, 96*8)
        self.projection = nn.Linear(96 * 8, lstm_hidden)
        # ============ LSTM ============ 
        self.lstm = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout
        )
        # ============ 分类头 ============
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        # 输入归一化（每通道单独）
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)
        # CNN Backbone
        x = self.cnn(x)          # (B, 96, 8, 8)
        B, C, H, W = x.shape
        # 转为序列供 LSTM 输入
        x = x.view(B, H, C * W)  # (B, 8, 96*8)
        x = self.projection(x)   # (B, 8, lstm_hidden)
        # LSTM
        x, _ = self.lstm(x)
        x = x.mean(dim=1)        # (B, hidden)
        # 分类头
        out = self.head(x)
        return torch.clamp(out, -20, 20)
    def extract_feature(self, x):
        # 输入归一化（与 forward 保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # CNN Backbone
        x = self.cnn(x)                     # (B, 96, 8, 8)
        B, C, H, W = x.shape

        # 转为序列供 LSTM 输入
        x = x.view(B, H, C * W)             # (B, 8, 96*8)
        x = self.projection(x)              # (B, 8, lstm_hidden)

        # LSTM
        x, _ = self.lstm(x)                 # (B, 8, lstm_hidden)
        x = x.mean(dim=1)                   # (B, lstm_hidden)

        # 提取分类头之前的特征（LayerNorm + Linear + GELU）
        x = self.head[0](x)                 # LayerNorm
        x = self.head[1](x)                 # Linear(lstm_hidden, 128)
        x = self.head[2](x)                 # GELU
        return x

#mobileNet：
class DepthwiseSeparableConv(nn.Module):
    """MobileNet Depthwise + Pointwise卷积"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_relu = nn.ReLU(inplace=True)

        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.pw_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.dw_bn(x)
        x = self.dw_relu(x)

        x = self.pointwise(x)
        x = self.pw_bn(x)
        x = self.pw_relu(x)
        return x
class MobileNet_MultiChannel(nn.Module):
    """多通道 MobileNet baseline（适配4通道传感器）"""
    def __init__(self, in_channels=4, num_classes=4):
        super().__init__()

        # 输入卷积
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # MobileNet 主干
        self.layers = nn.Sequential(
            DepthwiseSeparableConv(32,   64, stride=1),
            DepthwiseSeparableConv(64,  128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=1),
            DepthwiseSeparableConv(256, 512, stride=2),
            *[DepthwiseSeparableConv(512, 512, stride=1) for _ in range(5)],
            DepthwiseSeparableConv(512, 1024, stride=2),
            DepthwiseSeparableConv(1024, 1024, stride=1),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        # 归一化
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)

        x = self.conv1(x)
        x = self.layers(x)
        x = self.pool(x).flatten(1)
        out = self.fc(x)
        return torch.clamp(out, -20, 20)
    def extract_feature(self, x):
        # 输入归一化（与 forward 保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # MobileNet 主干
        x = self.conv1(x)
        x = self.layers(x)
        x = self.pool(x)           # (B, 1024, 1, 1)
        x = x.flatten(1)           # (B, 1024)

        return x
    
class MobileNet_SingleChannel(nn.Module):
    """单通道 MobileNet baseline（适配1通道传感器）"""
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()

        # 输入卷积（32 → 16，保证公平）
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.layers = nn.Sequential(
            DepthwiseSeparableConv(16,   32, stride=1),
            DepthwiseSeparableConv(32,   64, stride=2),
            DepthwiseSeparableConv(64,   64, stride=1),
            DepthwiseSeparableConv(64,  128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2),
            *[DepthwiseSeparableConv(256, 256, stride=1) for _ in range(5)],
            DepthwiseSeparableConv(256, 512, stride=2),
            DepthwiseSeparableConv(512, 512, stride=1),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)

        x = self.conv1(x)
        x = self.layers(x)
        x = self.pool(x).flatten(1)
        out = self.fc(x)
        return torch.clamp(out, -20, 20)


# =========================
# VIT
# =========================
class TransformerEncoder(nn.Module):
    """标准 Transformer 编码器层堆叠"""
    def __init__(self, embed_dim, num_heads, ff_dim, depth, dropout):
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

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
class MultiChannel_2DViT(nn.Module):
    """4 通道 2D-CNN + ViT（MultiSense 扩展版）"""
    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        embed_dim=128,
        num_heads=4,
        depth=3,
        ff_dim=256,
        patch_size=4,
        dropout=0.1
    ):
        super().__init__()

        # ===== CNN Backbone（更宽通道） =====
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, 1, 1),  # 1→4 通道扩大
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(48, 96, 3, 1, 1),  # 32→48, 64→96
            nn.GroupNorm(12, 96),
            nn.GELU(),
            nn.MaxPool2d(2, 2),
        )

        # ===== Patch embedding =====
        self.patch_embed = nn.Conv2d(96, embed_dim,
                                     kernel_size=patch_size,
                                     stride=patch_size)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 256, embed_dim))

        # Transformer
        self.transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            depth=depth,
            dropout=dropout
        )

        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # ===== 输入归一化 =====
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)

        # ===== CNN =====
        x = self.cnn(x)          # (B, 96, H/4, W/4)

        # ===== Patch embedding =====
        x = self.patch_embed(x)  # (B, embed_dim, H', W')
        B, C, H, W = x.shape

        x = x.view(B, C, H*W).permute(0, 2, 1)  # (B, N, embed_dim)

        # ===== 位置编码 =====
        pos = self.pos_embed[:, :H*W, :]
        x = x + pos

        # ===== Transformer =====
        x = self.transformer(x)

        # ===== 全局池化 =====
        x = x.mean(dim=1)

        # ===== 分类头 =====
        out = self.head(x)
        return torch.clamp(out, -20, 20)
    def extract_feature(self, x):
        # 输入归一化
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # CNN Backbone
        x = self.cnn(x)                     # (B, 96, H/4, W/4)

        # Patch embedding
        x = self.patch_embed(x)             # (B, embed_dim, H', W')
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)  # (B, N, embed_dim)

        # 位置编码
        pos = self.pos_embed[:, :H * W, :]   # 取对应长度的位置编码
        x = x + pos

        # Transformer
        x = self.transformer(x)              # (B, N, embed_dim)

        # 全局池化（取序列均值）
        x = x.mean(dim=1)                    # (B, embed_dim)

        # 提取分类头之前的特征（LayerNorm + Linear + GELU）
        x = self.head[0](x)                  # LayerNorm(embed_dim)
        x = self.head[1](x)                  # Linear(embed_dim, 128)
        x = self.head[2](x)                  # GELU
        return x
class SingleChannel_2DViT(nn.Module):
    """单通道 2D-CNN + ViT"""
    def __init__(
        self,
        in_channels=1,
        num_classes=4,
        embed_dim=128,
        num_heads=4,
        depth=3,
        ff_dim=256,
        patch_size=4,
        dropout=0.1
    ):
        super().__init__()

        # ====== CNN Backbone（降采样 + 特征提取） ======
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2, 2),
        )

        # ====== Patch Embedding ======
        # 输入尺寸假设为 H x W，经两次 pool → H/4 x W/4
        self.patch_embed = nn.Conv2d(64, embed_dim,
                                     kernel_size=patch_size,
                                     stride=patch_size)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 256, embed_dim))

        # Transformer 编码器
        self.transformer = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            depth=depth,
            dropout=dropout
        )

        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # ===== 输入归一化 =====
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (x.std(dim=[2,3], keepdim=True) + 1e-6)

        # ===== CNN =====
        x = self.cnn(x)         # (B, 64, H/4, W/4)

        # ===== Patch embedding =====
        x = self.patch_embed(x)  # (B, embed_dim, H', W')
        B, C, H, W = x.shape

        x = x.view(B, C, H*W).permute(0, 2, 1)  # (B, N, embed_dim)

        # ===== 加位置编码 =====
        pos = self.pos_embed[:, :H*W, :]
        x = x + pos

        # ===== Transformer =====
        x = self.transformer(x)

        # ===== 全局池化 =====
        x = x.mean(dim=1)

        # 分类头
        out = self.head(x)
        return torch.clamp(out, -20, 20)



# =========================
#_ResNet18
# =========================
class BasicBlockLite(nn.Module):
    """简化版 ResNet BasicBlock（性能弱，去掉 BN2）"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1, bias=False)
        # 简化：去掉 bn2，性能稍弱
        # 如果维度不同，用 1x1 卷积调整
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.conv2(out)
        if self.shortcut is not None:
            x = self.shortcut(x)
        out = F.relu(out + x)
        return out
class MultiChannel_ResNet18(nn.Module):
    """4 通道 ResNet18"""
    def __init__(self, in_channels=4, num_classes=4):
        super().__init__()
        # stem
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        # ResNet18 stages
        self.layer1 = self._make_layer(32, 32, stride=1, blocks=2)
        self.layer2 = self._make_layer(32, 64, stride=2, blocks=2)
        self.layer3 = self._make_layer(64, 96, stride=2, blocks=2)
        self.layer4 = self._make_layer(96, 128, stride=2, blocks=2)
        # head
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)
    def _make_layer(self, in_c, out_c, stride, blocks):
        layers = [BasicBlockLite(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlockLite(out_c, out_c, 1))
        return nn.Sequential(*layers)
    def forward(self, x):
        # 归一化（保持接口一致）
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (
             x.std(dim=[2,3], keepdim=True) + 1e-6)
        # stem
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        # ResNet stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # head
        x = self.avg(x).flatten(1)
        out = self.fc(x)
        return torch.clamp(out, -20, 20)
    def extract_feature(self, x):
        # 输入归一化（与 forward 保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # stem
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        # ResNet stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # 全局平均池化并展平（不经过分类层）
        x = self.avg(x).flatten(1)   # (B, 128)
        return x



class SingleChannel_ResNet18(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super(SingleChannel_ResNet18, self).__init__()
        # 原 64 -> 16
        self.in_planes = 16
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        # 每个 layer 的通道数减为 1/4
        self.layer1 = self._make_layer(16, 2, stride=1)   # 原 64
        self.layer2 = self._make_layer(32, 2, stride=2)   # 原 128
        self.layer3 = self._make_layer(64, 2, stride=2)   # 原 256
        self.layer4 = self._make_layer(128, 2, stride=2)  # 原 512
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)  # 128 -> num_classes
    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlockLite(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))  # (B,16,H/2,W/2)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.layer1(x)      # 16
        x = self.layer2(x)      # 32
        x = self.layer3(x)      # 64
        x = self.layer4(x)      # 128
        x = self.avgpool(x)     # (B,128,1,1)
        x = torch.flatten(x, 1) # (B,128)
        x = self.fc(x)

        return x

# ------------------------------
# U-Net
# ------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)
# ------------------------------
# U-Net (4 通道输入)
# ------------------------------
class MultiChannel_UNet(nn.Module):
    def __init__(self, in_channels=4, num_classes=4):
        super().__init__()
        # 通道数(弱化版)
        c1, c2, c3, c4 = 32, 64, 128, 256

        # 编码器
        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)

        self.pool = nn.MaxPool2d(2)

        # 解码器
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = ConvBlock(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c2, c1)

        # 输出全局特征 -> 全连接分类头
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c1, num_classes)

    def forward(self, x):
        # 输入归一化（保持和 SmallResNet18 接口一致）
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (
             x.std(dim=[2,3], keepdim=True) + 1e-6)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))

        # 解码器
        x = self.up3(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec1(x)

        # 全局平均池化 + 全连接
        x = self.global_avg(x)      # (B, c1, 1, 1)
        x = torch.flatten(x, 1)     # (B, c1)
        out = self.fc(x)            # (B, num_classes)

        return out
    def extract_feature(self, x):
        # 输入归一化（与 forward 保持一致）
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))

        # 解码器
        x = self.up3(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec1(x)

        # 全局平均池化（不经过分类层）
        x = self.global_avg(x)      # (B, c1, 1, 1)
        x = torch.flatten(x, 1)     # (B, c1=32)
        return x
# ------------------------------
# 1 通道版 U-Net
# ------------------------------
class SingleChannel_UNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()
        # 通道为 4 通道版的四分之一
        c1, c2, c3, c4 = 8, 16, 32, 64

        # 编码器
        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)

        self.pool = nn.MaxPool2d(2)

        # 解码器
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = ConvBlock(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c2, c1)

        # 输出全局特征 -> 全连接分类头
        self.global_avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c1, num_classes)

    def forward(self, x):
        # 输入归一化（保持和 SmallResNet18 接口一致）
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (
             x.std(dim=[2,3], keepdim=True) + 1e-6)

        # 编码器
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))

        # 解码器
        x = self.up3(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec1(x)

        # 全局平均池化 + 全连接
        x = self.global_avg(x)      # (B, c1, 1, 1)
        x = torch.flatten(x, 1)     # (B, c1)
        out = self.fc(x)            # (B, num_classes)

        return out



class MultiChannel_HC_ResNet18(nn.Module):
    """4 通道 + Hyper-Connection ResNet18"""
    def __init__(self, in_channels=4, num_classes=4):
        super().__init__()
        # stem
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)

        # backbone
        self.layer1 = self._make_layer(32, 32, stride=1, blocks=2)
        self.layer2 = self._make_layer(32, 64, stride=2, blocks=2)
        self.layer3 = self._make_layer(64, 96, stride=2, blocks=2)
        self.layer4 = self._make_layer(96, 128, stride=2, blocks=2)

        self.avg = nn.AdaptiveAvgPool2d(1)

        # HC head：32 + 64 + 96 + 128 = 320
        self.fc = nn.Linear(320, num_classes)

    def _make_layer(self, in_c, out_c, stride, blocks):
        layers = [BasicBlockLite(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlockLite(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # normalization
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (
             x.std(dim=[2,3], keepdim=True) + 1e-6)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        f1 = self.layer1(x)   # (B,32,…)
        f2 = self.layer2(f1)  # (B,64,…)
        f3 = self.layer3(f2)  # (B,96,…)
        f4 = self.layer4(f3)  # (B,128,…)

        # HC
        v1 = self.avg(f1).flatten(1)
        v2 = self.avg(f2).flatten(1)
        v3 = self.avg(f3).flatten(1)
        v4 = self.avg(f4).flatten(1)

        feat = torch.cat([v1, v2, v3, v4], dim=1)
        out = self.fc(feat)

        return torch.clamp(out, -20, 20)



class SingleChannel_HC_ResNet18(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super().__init__()
        self.in_planes = 16

        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.layer1 = self._make_layer(16, 2, stride=1)
        self.layer2 = self._make_layer(32, 2, stride=2)
        self.layer3 = self._make_layer(64, 2, stride=2)
        self.layer4 = self._make_layer(128, 2, stride=2)

        self.avg = nn.AdaptiveAvgPool2d(1)
        # HC head：16+32+64+128 = 240
        self.fc = nn.Linear(240, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(BasicBlockLite(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 3, 2, 1)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        v1 = self.avg(f1).flatten(1)
        v2 = self.avg(f2).flatten(1)
        v3 = self.avg(f3).flatten(1)
        v4 = self.avg(f4).flatten(1)

        feat = torch.cat([v1, v2, v3, v4], dim=1)
        return self.fc(feat)

class MultiChannel_mHC_ResNet18(nn.Module):
    """
    MultiChannel ResNet18 with manifold-regularized Hyper-Connection (mHC-R)
    - 主分类：HC（不压缩）
    - mHC：仅用于深层辅助约束（layer3, layer4）
    """
    def __init__(self, in_channels=4, num_classes=4, embed_dim=64):
        super().__init__()

        # stem
        self.conv1 = nn.Conv2d(in_channels, 32, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(3, 2, 1)

        # backbone
        self.layer1 = self._make_layer(32, 32, 1, 2)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 96, 2, 2)
        self.layer4 = self._make_layer(96, 128, 2, 2)

        self.avg = nn.AdaptiveAvgPool2d(1)

        # ===== HC 主分类头（高维，不动）=====
        # 32 + 64 + 96 + 128 = 320
        self.fc = nn.Linear(320, num_classes)

        # ===== mHC 辅助投影（只作用于深层）=====
        self.proj3 = nn.Sequential(
            nn.Linear(96, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )
        self.proj4 = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.BatchNorm1d(embed_dim)
        )

    def _make_layer(self, in_c, out_c, stride, blocks):
        layers = [BasicBlockLite(in_c, out_c, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlockLite(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x, return_mhc=False):
        # normalization
        x = (x - x.mean(dim=[2,3], keepdim=True)) / (
             x.std(dim=[2,3], keepdim=True) + 1e-6)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        # ===== HC 主路径 =====
        v1 = self.avg(f1).flatten(1)
        v2 = self.avg(f2).flatten(1)
        v3 = self.avg(f3).flatten(1)
        v4 = self.avg(f4).flatten(1)

        feat = torch.cat([v1, v2, v3, v4], dim=1)
        out = self.fc(feat)

        # ===== mHC 辅助路径 =====
        if return_mhc:
            z3 = self.proj3(v3)
            z4 = self.proj4(v4)
            return torch.clamp(out, -20, 20), (z3, z4)

        return torch.clamp(out, -20, 20)




# ============================================================
# 1. 位置编码 — 不变
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, omega_base=1.0):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term * omega_base)
        pe[:, 1::2] = torch.cos(position * div_term * omega_base)
        self.register_buffer('pe', pe)

    def forward(self, t_indices):
        return self.pe[t_indices]


# ============================================================
# 2. 传感器编码器 (Sensor Encoder) — Conv2d, 不变
# ============================================================
class SensorEncoder(nn.Module):
    def __init__(self, in_channels=1, d_model=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, d_model // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        """
        x: (B * L_hat, in_channels, H, patch_w)
        return: (B * L_hat, d_model)
        """
        out = self.encoder(x)
        out = self.pool(out).squeeze(-1).squeeze(-1)
        return out


# ============================================================
# 3. 多图构建 — 不变
# ============================================================
class MultiGraphConstructor(nn.Module):
    def __init__(self, k_neighbors=5, sigma=1.0, decay_base=0.9):
        super().__init__()
        self.k = k_neighbors
        self.sigma = sigma
        self.decay_base = decay_base

    def _dot_product_sim(self, Z):
        return torch.matmul(Z, Z.transpose(-1, -2))

    def _knn_sim(self, Z):
        N = Z.shape[0]
        dist = torch.cdist(Z, Z, p=2)
        neg_dist = -dist
        _, topk_idx = torch.topk(neg_dist, min(self.k, N), dim=-1)
        mask = torch.zeros_like(neg_dist)
        mask.scatter_(-1, topk_idx, 1.0)
        return neg_dist * mask

    def _gaussian_sim(self, Z):
        dist_sq = torch.cdist(Z, Z, p=2).pow(2)
        return torch.exp(-dist_sq / (2 * self.sigma ** 2))

    def _normalize(self, mat):
        min_val = mat.min()
        max_val = mat.max()
        if max_val - min_val > 1e-8:
            return (mat - min_val) / (max_val - min_val)
        return mat

    def forward(self, Z, L_hat, M):
        B, N, d = Z.shape
        sim_dot = self._normalize(self._dot_product_sim(Z))
        sim_knn = self._normalize(self._knn_sim(Z))
        sim_gauss = self._normalize(self._gaussian_sim(Z))
        adj = (sim_dot + sim_knn + sim_gauss) / 3.0

        device = Z.device
        node_idx = torch.arange(N, device=device)
        t_indices = node_idx // M
        t_diff = torch.abs(t_indices.unsqueeze(0) - t_indices.unsqueeze(1)).float()
        decay = (self.decay_base ** t_diff).unsqueeze(0)
        adj = adj * decay
        return adj


# ============================================================
# 4. MMPN — 不变
# ============================================================
class MMPNLayer(nn.Module):
    def __init__(self, d_model, num_hops=3):
        super().__init__()
        self.num_hops = num_hops
        self.weights = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False) for _ in range(num_hops)
        ])
        self.weight_res = nn.Linear(d_model, d_model, bias=False)
        self.update_fn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, Z, adj):
        Q_agg = torch.zeros_like(Z)
        adj_power = torch.eye(adj.shape[-1], device=adj.device).unsqueeze(0)
        for s in range(self.num_hops):
            adj_power = torch.matmul(adj_power, adj) if s > 0 else adj_power
            Q_s = self.weights[s](torch.matmul(adj_power, Z))
            Q_agg = Q_agg + Q_s
        Q_res = self.weight_res(Z)
        return self.update_fn(Q_agg + Q_res)


# ============================================================
# 5. 滑动池化 — 不变
# ============================================================
class MovingPoolingGNN(nn.Module):
    def __init__(self, d_model, Kp=4, stride=1, num_hops=3):
        super().__init__()
        self.Kp = Kp
        self.stride = stride
        self.mmpn = MMPNLayer(d_model, num_hops=num_hops)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, Z, adj, L_hat, M):
        B = Z.shape[0]
        Z_reshaped = Z.view(B, L_hat, M, -1)
        window_outputs = []
        num_windows = max(1, (L_hat - self.Kp) // self.stride + 1)
        for w_idx in range(num_windows):
            start = w_idx * self.stride
            end = min(start + self.Kp, L_hat)
            Z_win = Z_reshaped[:, start:end, :, :]
            actual_kp = end - start
            Z_flat = Z_win.reshape(B, actual_kp * M, -1)
            node_start = start * M
            node_end = end * M
            adj_sub = adj[:, node_start:node_end, node_start:node_end]
            Z_updated = self.mmpn(Z_flat, adj_sub)
            Z_pool = Z_updated.view(B, actual_kp, M, -1).mean(dim=1)
            window_outputs.append(Z_pool)
        out = torch.stack(window_outputs, dim=1)
        out = out.reshape(B, -1, out.shape[-1])
        return self.proj(out)


# ============================================================
# 6. 单条流 — 不变
# ============================================================
class SingleStream(nn.Module):
    def __init__(self, d_model, num_hops=3):
        super().__init__()
        self.gnn_c1 = MovingPoolingGNN(d_model, Kp=4, stride=1, num_hops=num_hops)
        self.gnn_c2 = MovingPoolingGNN(d_model, Kp=4, stride=4, num_hops=num_hops)

    def forward(self, Z, adj, L_hat, M):
        return self.gnn_c1(Z, adj, L_hat, M), self.gnn_c2(Z, adj, L_hat, M)


# ============================================================
# 7. 域内融合 — 不变
# ============================================================
class DomainSpecificFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_c1, feat_c2, M):
        B = feat_c1.shape[0]
        f1 = feat_c1.view(B, -1, M, feat_c1.shape[-1]).mean(dim=2).mean(dim=1)
        f2 = feat_c2.view(B, -1, M, feat_c2.shape[-1]).mean(dim=2).mean(dim=1)
        return self.fc(torch.cat([f1, f2], dim=-1))


# ============================================================
# 8. 跨域融合 — 不变
# ============================================================
class CrossDomainFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_T = nn.Linear(d_model, 1, bias=False)
        self.W_F = nn.Linear(d_model, 1, bias=False)

    def forward(self, feat_T, feat_F):
        scores = torch.cat([self.W_T(feat_T), self.W_F(feat_F)], dim=-1)
        alpha = F.softmax(scores, dim=-1)
        return alpha[:, 0:1] * feat_T + alpha[:, 1:2] * feat_F


# ============================================================
# 9. 多流集成分类器 — 不变
# ============================================================
class MultiStreamClassifier(nn.Module):
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.fc_T = nn.Linear(d_model, num_classes)
        self.fc_F = nn.Linear(d_model, num_classes)
        self.fc_fuse = nn.Linear(d_model, num_classes)
        self.stream_weight = nn.Parameter(torch.ones(3, 1))

    def forward(self, feat_T, feat_F, feat_fuse):
        chi = F.softmax(self.stream_weight.squeeze(-1), dim=0)
        return chi[0] * self.fc_T(feat_T) + chi[1] * self.fc_F(feat_F) + chi[2] * self.fc_fuse(feat_fuse)


# ============================================================
# 10. 主模型 — ★★★ 修复版 ★★★
#     输入: (B, C, H, W)  标准图像格式
#     你的数据: (2800, 6, 224, 224) → B=2800, C=6, H=224, W=224
# ============================================================
class TF_FC_GNN(nn.Module):
    """
    输入: x (B, C, H, W)
          - B: batch size
          - C: 时频图通道数 (你的数据 C=6)
          - H: 频率维度
          - W: 时间维度
    输出: (B, num_classes)

    此处 M=1 (单传感器)，6个通道作为 Conv2d 的 in_channels
    """
    def __init__(
        self,
        in_channels=6,       # ★★★ 时频图的通道数, 你的数据是 6 ★★★
        tf_height=224,       # H: 频率维度
        tf_width=224,        # W: 时间维度
        segment_width=32,    # patch_w: 沿时间轴每段宽度
        d_model=64,
        num_classes=7,       # ★★★ 你的 label shape=(2800,7), 所以是 7 类 ★★★
        k_neighbors=5,
        sigma=1.0,
        decay_base=0.9,
        num_hops=3,
    ):
        super().__init__()
        self.M = 1  # ★ 单传感器, 6通道作为图像通道处理
        self.H = tf_height
        self.W = tf_width
        self.patch_w = segment_width
        self.L_hat = tf_width // segment_width  # 段数
        self.d_model = d_model
        self.in_channels = in_channels

        # ---- 位置编码 ----
        self.pos_enc = PositionalEncoding(d_model, max_len=self.L_hat + 1)

        # ---- 时域 & 频域 传感器编码器 (独立参数) ----
        self.sensor_encoder_T = SensorEncoder(in_channels, d_model)
        self.sensor_encoder_F = SensorEncoder(in_channels, d_model)

        # ---- 多图构建 ----
        self.graph_constructor = MultiGraphConstructor(
            k_neighbors=k_neighbors, sigma=sigma, decay_base=decay_base,
        )

        # ---- 双流 GNN ----
        self.time_stream = SingleStream(d_model, num_hops=num_hops)
        self.freq_stream = SingleStream(d_model, num_hops=num_hops)

        # ---- 融合 & 分类 ----
        self.domain_fusion_T = DomainSpecificFusion(d_model)
        self.domain_fusion_F = DomainSpecificFusion(d_model)
        self.cross_fusion = CrossDomainFusion(d_model)
        self.classifier = MultiStreamClassifier(d_model, num_classes)

    def _segment_tf(self, x):
        """
        将时频图沿时间轴(W维度)分段:
        x: (B, C, H, W) → (B * L_hat, C, H, patch_w)
        """
        B, C, H, W = x.shape
        # 截断
        W_used = self.L_hat * self.patch_w
        x = x[:, :, :, :W_used]
        # (B, C, H, L_hat, patch_w)
        x = x.reshape(B, C, H, self.L_hat, self.patch_w)
        # (B, L_hat, C, H, patch_w)
        x = x.permute(0, 3, 1, 2, 4)
        # (B * L_hat, C, H, patch_w)
        x = x.reshape(B * self.L_hat, C, H, self.patch_w)
        return x

    def _build_node_features(self, x_segmented, B, encoder):
        """
        x_segmented: (B * L_hat, C, H, patch_w)
        return: (B, L_hat, d_model)   因为 M=1
        """
        z = encoder(x_segmented)  # (B*L_hat, d_model)
        z = z.reshape(B, self.L_hat, self.d_model)

        t_indices = torch.arange(self.L_hat, device=z.device)
        pe = self.pos_enc(t_indices)  # (L_hat, d_model)
        z = z + pe.unsqueeze(0)  # (B, L_hat, d_model)
        return z

    def forward(self, x):
        """
        x: (B, C, H, W) — 直接输入时频图
           你的数据: (batch, 6, 224, 224)
        """
        B = x.shape[0]

        # ============ 1. 分段 ============
        x_seg = self._segment_tf(x)  # (B*L_hat, C, H, patch_w)

        # ============ 2. 时域流 ============
        Z_T = self._build_node_features(x_seg, B, self.sensor_encoder_T)
        adj_T = self.graph_constructor(Z_T, self.L_hat, self.M)
        feat_T_c1, feat_T_c2 = self.time_stream(Z_T, adj_T, self.L_hat, self.M)
        feat_T = self.domain_fusion_T(feat_T_c1, feat_T_c2, self.M)

        # ============ 3. 频域流 ============
        Z_F = self._build_node_features(x_seg, B, self.sensor_encoder_F)
        adj_F = self.graph_constructor(Z_F, self.L_hat, self.M)
        feat_F_c1, feat_F_c2 = self.freq_stream(Z_F, adj_F, self.L_hat, self.M)
        feat_F = self.domain_fusion_F(feat_F_c1, feat_F_c2, self.M)

        # ============ 4. 跨域融合 ============
        feat_fused = self.cross_fusion(feat_T, feat_F)

        # ============ 5. 分类 ============
        return self.classifier(feat_T, feat_F, feat_fused)
    def extract_feature(self, x):
        """
        提取融合后的特征（不经过分类头）
        return: (B, d_model)
        """
        B = x.shape[0]
        
        # 1. 分段
        x_seg = self._segment_tf(x)

        # 2. 时域流
        Z_T = self._build_node_features(x_seg, B, self.sensor_encoder_T)
        adj_T = self.graph_constructor(Z_T, self.L_hat, self.M)
        feat_T_c1, feat_T_c2 = self.time_stream(Z_T, adj_T, self.L_hat, self.M)
        feat_T = self.domain_fusion_T(feat_T_c1, feat_T_c2, self.M)

        # 3. 频域流
        Z_F = self._build_node_features(x_seg, B, self.sensor_encoder_F)
        adj_F = self.graph_constructor(Z_F, self.L_hat, self.M)
        feat_F_c1, feat_F_c2 = self.freq_stream(Z_F, adj_F, self.L_hat, self.M)
        feat_F = self.domain_fusion_F(feat_F_c1, feat_F_c2, self.M)

        # 4. 跨域融合并返回
        feat_fused = self.cross_fusion(feat_T, feat_F)
        return feat_fused


# ============================================================
# 图神经网络 辅助模块：从 CNN 特征图构建图结构（kNN 图）
# ============================================================

def build_knn_graph(features, k=8):
    """
    根据节点特征构建 kNN 图，返回邻接矩阵（对称化）。

    Args:
        features: (B, N, D) 节点特征
        k: 每个节点连接的最近邻数量
    Returns:
        adj: (B, N, N) 邻接矩阵（对称化 + 自环 + 归一化）
    """
    B, N, D = features.shape

    # 计算 pairwise 距离
    dist = torch.cdist(features, features)  # (B, N, N)

    # ✅ 修复：用 mask 替代 fill_diagonal_（3D 张量 B≠N 时 fill_diagonal_ 会报错）
    diag_mask = torch.eye(N, dtype=torch.bool, device=features.device)  # (N, N)
    dist = dist.masked_fill(diag_mask.unsqueeze(0), float('inf'))       # 广播到 (B, N, N)

    # 取 k 近邻（排除自身）
    _, indices = torch.topk(dist, k, dim=-1, largest=False)  # (B, N, k)

    # 构建邻接矩阵
    adj = torch.zeros(B, N, N, device=features.device)
    adj.scatter_(2, indices, 1.0)

    # 对称化：A = A + A^T
    adj = adj + adj.transpose(1, 2)
    adj = (adj > 0).float()

    # 添加自环
    adj = adj + torch.eye(N, device=features.device).unsqueeze(0)

    # 对称归一化：D^{-1/2} A D^{-1/2}
    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1)  # (B, N, 1)
    deg_inv_sqrt = deg.pow(-0.5)
    adj = deg_inv_sqrt * adj * deg_inv_sqrt.transpose(1, 2)

    return adj


# ============================================================
#  GCN 图卷积层（纯 PyTorch 实现，不依赖 PyG）
# ============================================================

class GCNLayer(nn.Module):
    """
    图卷积层：X' = σ(Â X W + b)
    Â 为归一化邻接矩阵（含自环），支持批量处理。
    """
    def __init__(self, in_dim, out_dim, dropout=0.1, activation=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x, adj):
        """
        Args:
            x: (B, N, D_in)
            adj: (B, N, N) 归一化邻接矩阵
        """
        out = torch.bmm(adj, x)    # (B, N, D_in)
        out = self.linear(out)      # (B, N, D_out)
        out = self.norm(out)

        if self.activation:
            out = F.gelu(out)
        out = self.dropout(out)
        return out


# ============================================================
#  GAT 图注意力层（纯 PyTorch 实现，不依赖 PyG）
# ============================================================

class GATLayer(nn.Module):
    """
    多头图注意力层（Multi-Head GAT）。
    使用加性注意力计算邻居权重，支持批量处理。
    """
    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.1,
                 concat=True, activation=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.concat = concat
        assert out_dim % num_heads == 0

        self.W = nn.Linear(in_dim, out_dim, bias=False)

        self.a_left = nn.Parameter(torch.empty(num_heads, self.head_dim, 1))
        self.a_right = nn.Parameter(torch.empty(num_heads, self.head_dim, 1))
        nn.init.xavier_uniform_(self.a_left)
        nn.init.xavier_uniform_(self.a_right)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x, adj):
        """
        Args:
            x: (B, N, D_in)
            adj: (B, N, N) 邻接矩阵（用于 mask，非零位置表示有边）
        """
        B, N, _ = x.shape
        H, D = self.num_heads, self.head_dim

        h = self.W(x)                         # (B, N, H*D)
        h = h.view(B, N, H, D)               # (B, N, H, D)

        # 注意力系数
        attn_left = torch.einsum('bnhd,hdo->bnho', h, self.a_left).squeeze(-1)   # (B, N, H)
        attn_right = torch.einsum('bnhd,hdo->bnho', h, self.a_right).squeeze(-1) # (B, N, H)

        e = attn_left.unsqueeze(2) + attn_right.unsqueeze(1)  # (B, N, N, H)
        e = self.leaky_relu(e)

        # Mask：只保留有边的位置
        mask = (adj > 0).unsqueeze(-1)        # (B, N, N, 1)
        e = e.masked_fill(~mask, float('-inf'))

        # Softmax
        alpha = F.softmax(e, dim=2)           # (B, N, N, H)
        alpha = alpha.masked_fill(alpha.isnan(), 0.0)
        alpha = self.dropout(alpha)

        # 加权聚合
        out = torch.einsum('bnmh,bmhd->bnhd', alpha, h)  # (B, N, H, D)

        if self.concat:
            out = out.reshape(B, N, H * D)
        else:
            out = out.mean(dim=2)

        out = self.norm(out)
        if self.activation:
            out = F.gelu(out)
        out = self.dropout(out)
        return out


# ============================================================
#  共享 CNN Backbone
# ============================================================

def _make_cnn(in_channels):
    """
    构建 CNN Backbone。
    输入 (B, in_channels, 224, 224)
    输出 (B, 96, H', W')  —— H', W' 取决于 AdaptiveAvgPool2d 的 pool_size
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, 48, 3, 1, 1),
        nn.GroupNorm(6, 48),
        nn.GELU(),
        nn.MaxPool2d(2, 2),              # 224 -> 112

        nn.Conv2d(48, 96, 3, 1, 1),
        nn.GroupNorm(12, 96),
        nn.GELU(),
        nn.MaxPool2d(2, 2),              # 112 -> 56

        # ✅ 新增：自适应池化，控制节点数 N = pool_size²
        # 默认 pool_size=14 → N=196，平衡计算量与空间分辨率
        nn.AdaptiveAvgPool2d(14),        # 56 -> 14
    )


# ============================================================
#  模型一：MultiChannel_2DGCN（CNN + 图卷积网络）
# ============================================================

class MultiChannel_2DGCN(nn.Module):
    """
    多通道 2D-CNN + GCN

    流程：
        输入 → CNN Backbone → AdaptiveAvgPool → 展平为节点序列
             → 构建 kNN 图 → 多层 GCN 消息传递 → 全局池化 → 分类头

    Args:
        in_channels:  输入通道数（匹配数据，如 6）
        num_classes:  分类类别数
        hidden_dim:   GCN 隐藏维度
        num_layers:   GCN 层数
        knn_k:        kNN 图的邻居数
        pool_size:    AdaptiveAvgPool 输出边长，节点数 N = pool_size²
        dropout:      Dropout 率
    """
    def __init__(
        self,
        in_channels=6,        # ✅ 改为 6，匹配数据 shape (B, 6, 224, 224)
        num_classes=7,        # ✅ 改为 7，匹配 label shape (B, 7)
        hidden_dim=192,
        num_layers=4,
        knn_k=8,
        pool_size=14,         # ✅ 新增：控制节点数 N = pool_size²
        dropout=0.1,
    ):
        super().__init__()
        self.knn_k = knn_k
        self.pool_size = pool_size

        # ===== CNN Backbone =====
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, 1, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.MaxPool2d(2, 2),              # 224 -> 112

            nn.Conv2d(48, 96, 3, 1, 1),
            nn.GroupNorm(12, 96),
            nn.GELU(),
            nn.MaxPool2d(2, 2),              # 112 -> 56

            nn.AdaptiveAvgPool2d(pool_size), # 56 -> pool_size (默认14)
        )

        # ===== 节点特征投影 =====
        self.proj = nn.Sequential(
            nn.Linear(96, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ===== GCN 消息传递层 =====
        self.gcn_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gcn_layers.append(
                GCNLayer(hidden_dim, hidden_dim, dropout=dropout, activation=True)
            )

        # ===== 分类头 =====
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # ===== 输入归一化 =====
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # ===== CNN =====
        x = self.cnn(x)                       # (B, 96, pool_size, pool_size)
        B, C, H, W = x.shape

        # ===== 展平为节点序列 =====
        x = x.view(B, C, H * W).permute(0, 2, 1)  # (B, N, 96)  N = pool_size²

        # ===== 构建 kNN 图 =====
        adj = build_knn_graph(x, k=self.knn_k)     # (B, N, N)

        # ===== 节点特征投影 =====
        x = self.proj(x)                       # (B, N, hidden_dim)

        # ===== GCN 消息传递 =====
        for layer in self.gcn_layers:
            x = x + layer(x, adj)              # 残差连接

        # ===== 全局池化 =====
        x = x.mean(dim=1)                      # (B, hidden_dim)

        # ===== 分类头 =====
        out = self.head(x)
        return torch.clamp(out, -20, 20)

    def extract_feature(self, x):
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        x = self.cnn(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)
        adj = build_knn_graph(x, k=self.knn_k)
        x = self.proj(x)
        for layer in self.gcn_layers:
            x = x + layer(x, adj)
        x = x.mean(dim=1)
        x = self.head[0](x)   # LayerNorm
        x = self.head[1](x)   # Linear(hidden_dim, 128)
        x = self.head[2](x)   # GELU
        return x


# ============================================================
#  模型二：MultiChannel_2DGAT（CNN + 图注意力网络）
# ============================================================

class MultiChannel_2DGAT(nn.Module):
    """
    多通道 2D-CNN + GAT

    流程：
        输入 → CNN Backbone → AdaptiveAvgPool → 展平为节点序列
             → 构建 kNN 图 → 多层 GAT 注意力聚合 → 全局池化 → 分类头

    Args:
        in_channels:  输入通道数（匹配数据，如 6）
        num_classes:  分类类别数
        hidden_dim:   GAT 总输出维度（= num_heads × head_dim）
        num_heads:    注意力头数
        num_layers:   GAT 层数
        knn_k:        kNN 图的邻居数
        pool_size:    AdaptiveAvgPool 输出边长，节点数 N = pool_size²
        dropout:      Dropout 率
    """
    def __init__(
        self,
        in_channels=6,        # ✅ 改为 6
        num_classes=7,        # ✅ 改为 7
        hidden_dim=128,
        num_heads=4,
        num_layers=4,
        knn_k=8,
        pool_size=14,         # ✅ 新增
        dropout=0.1,
    ):
        super().__init__()
        self.knn_k = knn_k
        self.pool_size = pool_size

        # ===== CNN Backbone =====
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, 1, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.MaxPool2d(2, 2),              # 224 -> 112

            nn.Conv2d(48, 96, 3, 1, 1),
            nn.GroupNorm(12, 96),
            nn.GELU(),
            nn.MaxPool2d(2, 2),              # 112 -> 56

            nn.AdaptiveAvgPool2d(pool_size), # 56 -> pool_size (默认14)
        )

        # ===== 节点特征投影 =====
        self.proj = nn.Sequential(
            nn.Linear(96, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ===== GAT 注意力层 =====
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers - 1):
            self.gat_layers.append(
                GATLayer(hidden_dim, hidden_dim,
                         num_heads=num_heads, dropout=dropout,
                         concat=True, activation=True)
            )
        self.gat_layers.append(
            GATLayer(hidden_dim, hidden_dim,
                     num_heads=num_heads, dropout=dropout,
                     concat=True, activation=False)
        )

        # ===== 分类头 =====
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # ===== 输入归一化 =====
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # ===== CNN =====
        x = self.cnn(x)                       # (B, 96, pool_size, pool_size)
        B, C, H, W = x.shape

        # ===== 展平为节点序列 =====
        x = x.view(B, C, H * W).permute(0, 2, 1)  # (B, N, 96)

        # ===== 构建 kNN 图 =====
        adj = build_knn_graph(x, k=self.knn_k)     # (B, N, N)

        # ===== 节点特征投影 =====
        x = self.proj(x)                       # (B, N, hidden_dim)

        # ===== GAT 注意力聚合 =====
        for layer in self.gat_layers:
            x = x + layer(x, adj)              # 残差连接

        # ===== 全局池化 =====
        x = x.mean(dim=1)                      # (B, hidden_dim)

        # ===== 分类头 =====
        out = self.head(x)
        return torch.clamp(out, -20, 20)

    def extract_feature(self, x):
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
        x = self.cnn(x)
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)
        adj = build_knn_graph(x, k=self.knn_k)
        x = self.proj(x)
        for layer in self.gat_layers:
            x = x + layer(x, adj)
        x = x.mean(dim=1)
        x = self.head[0](x)   # LayerNorm
        x = self.head[1](x)   # Linear(hidden_dim, 128)
        x = self.head[2](x)   # GELU
        return x


# ========================图神经网络结束






if __name__ == "__main__":
    # 测试模型结构
    model1 = MultiChannelCNN(in_channels=4, num_classes=4)
    model2 = SingleChannel_2DCNN_LSTM(in_channels=1, num_classes=4)

    x1 = torch.randn(2, 4, 64, 64)  # 多通道输入
    x2 = torch.randn(2, 1, 64, 64)  # 单通道输入

    out1 = model1(x1)
    out2 = model2(x2)

    print("MultiChannelCNN output shape:", out1.shape)  # 应为 (2, 4)
    print("SingleChannel_2DCNN_LSTM output shape:", out2.shape)  # 应为 (2, 4)          