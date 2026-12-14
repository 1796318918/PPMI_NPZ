import torch
import torch.nn as nn

class Conv3dBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, groups=1, bias=False):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        # 残差连接
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class GlobalContextModule3D(nn.Module):
    """
    全局上下文模块（简化版LVC）

    功能：
    - 全局平均池化捕捉统计信息
    - 学习通道注意力权重
    - 类似SENet但更轻量
    """

    def __init__(self, channels, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _, _ = x.size()

        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)

class LocalFeatureModule3D(nn.Module):
    """
    局部特征模块（简化版LightMLP）

    功能：
    - 深度可分离卷积提取局部特征
    - 减少参数量
    - 保留空间细节
    """

    def __init__(self, channels, expansion=2):
        super().__init__()

        hidden_channels = channels * expansion

        # 深度可分离卷积
        self.dwconv = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True)
        )

        # 点卷积（通道混合）
        self.pwconv = nn.Sequential(
            nn.Conv3d(channels, hidden_channels, 1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, channels, 1, bias=False),
            nn.BatchNorm3d(channels)
        )

    def forward(self, x):
        # 深度卷积
        out = self.dwconv(x)
        # 点卷积
        out = self.pwconv(out)
        return out


class HybridBlock3D(nn.Module):
    """
    3D Hybrid Block

    设计：BasicBlock的结构 + 全局上下文 + 局部增强

    架构：
      Input
        ↓
      Conv1 (可能有下采样)
        ↓
      [Global Context] + [Local Feature]
        ↓
      Conv2
        ↓
      Residual Connection
        ↓
      Output
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1,
                 use_global=True, use_local=True, reduction=16):
        super().__init__()

        # 第一层卷积（可能下采样）
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 全局上下文模块
        self.use_global = use_global
        if use_global:
            self.global_context = GlobalContextModule3D(out_channels, reduction)

        # 局部特征模块
        self.use_local = use_local
        if use_local:
            self.local_feature = LocalFeatureModule3D(out_channels)

        # 第二层卷积
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        # 残差连接（下采样或通道变化）
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        identity = x

        # 第一层
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 全局上下文增强
        if self.use_global:
            out = self.global_context(out)

        # 局部特征增强
        if self.use_local:
            local_feat = self.local_feature(out)
            out = out + local_feat  # 残差连接

        # 第二层
        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out