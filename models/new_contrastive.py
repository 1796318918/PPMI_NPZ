import torch
import torch.nn as nn
from models.new_basicblock import BasicBlock3D, HybridBlock3D
class HybridResNet3D(nn.Module):
    """
    3D HybridResNet Encoder

    架构（类似ResNet18）：
    - Stem: 初始卷积 + 池化
    - Layer1: 2 blocks, 64 channels  (stride=1, 不下采样)
    - Layer2: 2 blocks, 128 channels (stride=2, 下采样)
    - Layer3: 2 blocks, 256 channels (stride=2, 下采样)
    - Layer4: 2 blocks, 512 channels (stride=2, 下采样)

    输出：多尺度特征 [C1, C2, C3, C4]
    """

    def __init__(self, in_channels=1, base_channels=64,
                 block_nums=[2, 2, 2, 2],
                 block_type='hybrid_full'):
        """
        Args:
            in_channels: 输入通道数（医学影像通常是1）
            base_channels: 基础通道数
            block_nums: 每个layer的block数量
            block_type: 'basic', 'hybrid_light', 'hybrid_full'
        """
        super().__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels

        # Stem: 初始特征提取
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=7,
                      stride=2, padding=3, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        )

        if block_type == 'basic':
            block = BasicBlock3D
            use_global, use_local = False, False
        elif block_type == 'hybrid_light':
            block = HybridBlock3D
            use_global, use_local = True, False  # 只用全局
        elif block_type == 'hybrid_full':
            block = HybridBlock3D
            use_global, use_local = True, True  # 全局+局部
        else:
            raise ValueError(f"Unknown block_type: {block_type}")

        # Layer1: 64 channels, 不下采样
        self.layer1 = self._make_layer(
            block, base_channels, base_channels,
            block_nums[0], stride=1,
            use_global=use_global, use_local=use_local
        )

        # Layer2: 128 channels, stride=2下采样
        self.layer2 = self._make_layer(
            block, base_channels, base_channels * 2,
            block_nums[1], stride=2,
            use_global=use_global, use_local=use_local
        )

        # Layer3: 256 channels, stride=2下采样
        self.layer3 = self._make_layer(
            block, base_channels * 2, base_channels * 4,
            block_nums[2], stride=2,
            use_global=use_global, use_local=use_local
        )

        # Layer4: 512 channels, stride=2下采样
        self.layer4 = self._make_layer(
            block, base_channels * 4, base_channels * 8,
            block_nums[3], stride=2,
            use_global=use_global, use_local=use_local
        )

        # 初始化权重
        self._initialize_weights()

    def _make_layer(self, block, in_channels, out_channels, num_blocks,
                    stride=1, use_global=True, use_local=True):
        """构建一个layer（多个block）"""
        layers = []

        # 第一个block（可能有下采样）
        if block == BasicBlock3D:
            downsample = None
            if stride != 1 or in_channels != out_channels:
                downsample = nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
                    nn.BatchNorm3d(out_channels)
                )
            layers.append(block(in_channels, out_channels, stride, downsample))
        else:  # HybridBlock3D
            layers.append(block(in_channels, out_channels, stride,
                                use_global=use_global, use_local=use_local))

        # 后续blocks（不下采样）
        for _ in range(1, num_blocks):
            if block == BasicBlock3D:
                layers.append(block(out_channels, out_channels))
            else:
                layers.append(block(out_channels, out_channels, stride=1,
                                    use_global=use_global, use_local=use_local))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播，输出多尺度特征

        输入: (B, 1, 91, 109, 91)
        输出: List[Tensor]
            - C1: (B, 64,  23, 28, 23)   # stem后，下采样4倍
            - C2: (B, 128, 12, 14, 12)   # layer2后，下采样8倍
            - C3: (B, 256, 6,  7,  6)    # layer3后，下采样16倍
            - C4: (B, 512, 3,  4,  3)    # layer4后，下采样32倍
        """
        features = []

        # Stem
        x = self.stem(x)  # 下采样4倍: (B, 64, 23, 28, 23)

        # Layer1 (不下采样)
        c1 = self.layer1(x)  # (B, 64, 23, 28, 23)
        features.append(c1)

        # Layer2 (下采样2倍)
        c2 = self.layer2(c1)  # (B, 128, 12, 14, 12)
        features.append(c2)

        # Layer3 (下采样2倍)
        c3 = self.layer3(c2)  # (B, 256, 6, 7, 6)
        features.append(c3)

        # Layer4 (下采样2倍)
        c4 = self.layer4(c3)  # (B, 512, 3, 4, 3)
        features.append(c4)

        return features

class MyModel(nn.Module):
    """
    接受(batch,2,91,109,91)的输入
    然后按通道拆成两个 batch,1,91,109,91分别为 fa，gm
    分别进入 encoder后变成 feature特征图
    然后池化变成 batch,channels,1,1,1 -> batch,channels
    """
    def __init__(self, in_channels=1, base_channels=64, num_classes=2,
                 block_nums=[2, 2, 2, 2],
                 block_type='hybrid_full'):
        super().__init__()
        self.encoder_fa = HybridResNet3D(in_channels=in_channels, base_channels=base_channels,
                                         block_nums=block_nums, block_type=block_type)
        self.encoder_gm = HybridResNet3D(in_channels=in_channels, base_channels=base_channels,
                                         block_nums=block_nums, block_type=block_type)
        # self.freq_fusion = FrequencyFusion()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512 * 2, num_classes)

    def forward(self, fa, gm):
        # 拆分FA与GM
        fa_features = self.encoder_fa(fa)
        gm_features = self.encoder_gm(gm)
        if isinstance(fa_features, (list, tuple)):
            fa_features = fa_features[-1]
            gm_features = gm_features[-1]

        fa_vec = self.pool(fa_features)
        gm_vec = self.pool(gm_features)
        features = torch.cat([fa_vec, gm_vec], dim=1)
        features = torch.flatten(features, 1)

        out = self.fc(features)
        return features, out

if __name__ == '__main__':
    batch_size = 2
    fa = torch.randn(batch_size, 1, 91, 109, 91)
    gm = torch.randn(batch_size, 1, 91, 109, 91)
    model = MyModel()
    with torch.no_grad():
        features, out = model(fa,gm)
    print(out)
    print(features.shape)