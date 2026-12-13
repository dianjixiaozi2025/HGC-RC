import torch
import torch.nn as nn
import torch.nn.functional as F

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
        mhc_weight=0.3,
        mhc_L2_weight=1.0,
        mhc_L3_weight=1.0
    ):
        super().__init__()

        self.mhc_weight = mhc_weight
        self.mhc_L2_weight = mhc_L2_weight
        self.mhc_L3_weight = mhc_L3_weight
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
        z_mhc = 0.5 * (self.mhc_L2_weight * z_l2 + self.mhc_L3_weight * z_l3) * (self.mhc_L2_weight + self.mhc_L3_weight)/2.0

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


class SimpleViT(nn.Module):
    """
    Minimal ViT: Patch embedding + Transformer encoder
    """
    def __init__(self, embed_dim=128, num_heads=2, depth=1, ff_dim=256, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        # x: (B, N_tokens, D)
        return self.transformer(x)

# -------------------------------
# CNN + ViT baseline
# -------------------------------
class CNN_ViT(nn.Module):
    """
    CNN + standard ViT baseline
    Backbone same as CrossSense, no mHC
    """
    def __init__(self, in_channels=4, num_classes=4,
                 embed_dim=128, depth=2, num_heads=4,
                 dropout=0.1):
        super().__init__()

        # -------- CNN backbone --------
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(), nn.Dropout(dropout),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(), nn.Dropout(dropout),
            nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8))  # 保持 token 数 = 8
        )

        # -------- patch embedding --------
        self.embedding = nn.Linear(128 * 8, embed_dim)
        self.embedding_norm = nn.LayerNorm(embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        # -------- ViT --------
        self.vit = SimpleViT(embed_dim, num_heads, depth, ff_dim=256, dropout=dropout)

        # -------- Classification head --------
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # -------- input normalization --------
        x = (x - x.mean(dim=[2, 3], keepdim=True)) / \
            (x.std(dim=[2, 3], keepdim=True) + 1e-6)

        # -------- CNN backbone --------
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)

        B, C, H, W = x3.shape

        # -------- flatten spatial dimension as tokens --------
        tokens = x3.view(B, H, C * W)         # (B, 8, 128*8)
        tokens = self.embedding_dropout(
            self.embedding_norm(self.embedding(tokens))
        )                                      # (B, 8, embed_dim)

        # -------- ViT --------
        tokens = self.vit(tokens)

        # -------- classification --------
        x = tokens.mean(dim=1)                 # global average pooling
        out = self.head(x)

        return torch.clamp(out, -20, 20)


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