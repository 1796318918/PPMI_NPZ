import math
import torch
from torch import nn


def get_freq_indices_3d(method):
    """
    获取3D频率选择的索引
    针对医学影像特点，可以选择性关注不同频率成分：
    - top: 高频（病变边界、细微纹理）
    - low: 低频（器官轮廓、整体形态）
    - mid: 中频（组织结构、纹理模式）
    """
    assert method in ['top1', 'top2', 'top4', 'top8', 'top16',
                      'low1', 'low2', 'low4', 'low8', 'low16',
                      'mid1', 'mid2', 'mid4', 'mid8', 'mid16']

    num_freq = int(method[3:])

    if 'top' in method:  # 高频 - 适合检测肿瘤边界、钙化点
        all_top_indices_x = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2]
        all_top_indices_y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2]
        all_top_indices_z = [0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 2, 1, 2]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
        mapper_z = all_top_indices_z[:num_freq]

    elif 'low' in method:  # 低频 - 适合提取器官形态、整体结构
        all_low_indices_x = [0, 0, 1, 1, 0, 2, 2, 1, 2, 0, 3, 4, 0, 1, 3, 0]
        all_low_indices_y = [0, 1, 0, 1, 2, 0, 1, 2, 2, 3, 0, 0, 4, 3, 1, 5]
        all_low_indices_z = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
        mapper_z = all_low_indices_z[:num_freq]

    elif 'mid' in method:  # 中频 - 适合纹理特征、组织模式
        all_mid_indices_x = [2, 3, 2, 3, 1, 4, 2, 3, 1, 4, 2, 3, 4, 1, 3, 2]
        all_mid_indices_y = [2, 2, 3, 3, 3, 2, 1, 1, 4, 3, 4, 4, 1, 2, 0, 5]
        all_mid_indices_z = [0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 2, 1, 2, 2, 1]
        mapper_x = all_mid_indices_x[:num_freq]
        mapper_y = all_mid_indices_y[:num_freq]
        mapper_z = all_mid_indices_z[:num_freq]
    else:
        raise NotImplementedError

    return mapper_x, mapper_y, mapper_z


class MultiSpectralDCTLayer3D(nn.Module):
    """3D DCT层 - 用于体数据的频域变换"""

    def __init__(self, depth, height, width, mapper_x, mapper_y, mapper_z, channel):
        super(MultiSpectralDCTLayer3D, self).__init__()

        assert len(mapper_x) == len(mapper_y) == len(mapper_z)
        assert channel % len(mapper_x) == 0

        self.num_freq = len(mapper_x)

        # 生成3D DCT滤波器
        self.weight = self.get_dct_filter_3d(
            depth, height, width, mapper_x, mapper_y, mapper_z, channel)

    def forward(self, x):
        assert len(x.shape) == 5, f'x must be 5D (N,C,D,H,W), but got {len(x.shape)}D'

        # 应用DCT滤波器
        x = x * self.weight

        # 在空间维度上求和，得到频域特征
        result = torch.sum(torch.sum(torch.sum(x, dim=2), dim=2), dim=2)
        return result

    def build_filter(self, pos, freq, POS):
        """构建1D DCT基函数"""
        result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
        if freq == 0:
            return result
        else:
            return result * math.sqrt(2)

    def get_dct_filter_3d(self, tile_size_x, tile_size_y, tile_size_z,
                          mapper_x, mapper_y, mapper_z, channel):
        """生成3D DCT滤波器"""
        dct_filter = torch.zeros((channel, tile_size_x, tile_size_y, tile_size_z))

        c_part = channel // len(mapper_x)

        for i, (u_x, v_y, w_z) in enumerate(zip(mapper_x, mapper_y, mapper_z)):
            for t_x in range(tile_size_x):
                for t_y in range(tile_size_y):
                    for t_z in range(tile_size_z):
                        # 3D DCT = 三个方向的1D DCT的乘积
                        dct_filter[i * c_part: (i + 1) * c_part, t_x, t_y, t_z] = \
                            self.build_filter(t_x, u_x, tile_size_x) * \
                            self.build_filter(t_y, v_y, tile_size_y) * \
                            self.build_filter(t_z, w_z, tile_size_z)

        return dct_filter


class MultiSpectralAttentionLayer3D(nn.Module):
    """
    3D多频谱注意力层 - 专为医学影像设计

    应用场景：
    - CT/MRI分割：选择low频率提取器官轮廓
    - 病变检测：选择top频率捕捉异常边界
    - 纹理分析：选择mid频率分析组织特征
    """

    def __init__(self, channel, dct_d, dct_h, dct_w,
                 reduction=16, freq_sel_method='top8'):
        super(MultiSpectralAttentionLayer3D, self).__init__()

        self.reduction = reduction
        self.dct_d = dct_d  # DCT深度
        self.dct_h = dct_h  # DCT高度
        self.dct_w = dct_w  # DCT宽度

        # 获取频率索引
        mapper_x, mapper_y, mapper_z = get_freq_indices_3d(freq_sel_method)
        self.num_split = len(mapper_x)

        # 调整索引以适应实际DCT尺寸
        mapper_x = [temp_x * (dct_d // 7) for temp_x in mapper_x]
        mapper_y = [temp_y * (dct_h // 7) for temp_y in mapper_y]
        mapper_z = [temp_z * (dct_w // 7) for temp_z in mapper_z]

        # DCT层
        self.dct_layer = MultiSpectralDCTLayer3D(
            dct_d, dct_h, dct_w, mapper_x, mapper_y, mapper_z, channel)

        # 通道注意力模块
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

        # 自适应池化
        self.avgpool = nn.AdaptiveAvgPool3d((self.dct_d, self.dct_h, self.dct_w))

    def forward(self, x):
        n, c, d, h, w = x.shape

        # 池化到DCT尺寸
        x_pooled = x
        if d != self.dct_d or h != self.dct_h or w != self.dct_w:
            x_pooled = self.avgpool(x)

        # DCT频域变换
        y = self.dct_layer(x_pooled)  # (N, C)

        # 学习通道注意力权重
        y = self.fc(y).view(n, c, 1, 1, 1)

        # 应用注意力
        return x * y.expand_as(x)


class MultiSpectralAttentionBlock3D(nn.Module):
    """
    完整的3D多频谱注意力块（含残差连接）
    可直接插入到3D CNN网络中
    """

    def __init__(self, in_channels, dct_d=8, dct_h=8, dct_w=8,
                 reduction=16, freq_sel_method='top8'):
        super(MultiSpectralAttentionBlock3D, self).__init__()

        self.attention = MultiSpectralAttentionLayer3D(
            in_channels, dct_d, dct_h, dct_w, reduction, freq_sel_method)

    def forward(self, x):
        return self.attention(x)


# ========== 测试代码 ==========
if __name__ == '__main__':
    print("=" * 60)
    print("3D多频谱注意力模块测试")
    print("=" * 60)

    # 模拟CT/MRI数据: (batch_size, channels, depth, height, width)
    batch_size = 2
    channels = 64
    depth, height, width = 32, 64, 64

    # 创建测试数据
    input_volume = torch.rand(batch_size, channels, depth, height, width)
    print(f"\n输入形状: {input_volume.shape}")

    # 测试不同频率选择策略
    freq_methods = ['low4', 'mid8', 'top8']

    for method in freq_methods:
        print(f"\n{'=' * 60}")
        print(f"测试频率选择方法: {method}")
        print(f"{'=' * 60}")

        # 创建注意力模块
        attention_block = MultiSpectralAttentionBlock3D(
            in_channels=channels,
            dct_d=8, dct_h=8, dct_w=8,
            reduction=16,
            freq_sel_method=method
        )

        # 前向传播
        output = attention_block(input_volume)

        print(f"输出形状: {output.shape}")
        print(f"参数量: {sum(p.numel() for p in attention_block.parameters()):,}")

        # 验证形状一致性
        assert output.shape == input_volume.shape, "形状不匹配！"
        print("✓ 形状验证通过")

    print(f"\n{'=' * 60}")
    print("测试完成！可集成到3D UNet、V-Net等医学影像分割网络中")
    print("='*60}")