import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np
class S6Core(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 修正：dt 需要被投影到 d_inner 维度
        self.dt_rank = max(1, d_model // 16)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A 矩阵: [d_inner, d_state]
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float().repeat(self.d_inner, 1)))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # [B, L, d_inner]

        # 获取选择性参数
        x_db = self.x_proj(x)
        dt, B_mat, C_mat = x_db.split([self.dt_rank, self.d_state, self.d_state], dim=-1)

        # 离散化准备
        dt = F.softplus(self.dt_proj(dt))  # [B, L, d_inner]
        A = -torch.exp(self.A_log)  # [d_inner, d_state]

        # 初始化状态 h: [B, d_inner, d_state]
        h = torch.zeros(B, self.d_inner, self.d_state).to(x.device)
        y = []

        for t in range(L):
            x_t = x[:, t, :].unsqueeze(-1)  # [B, d_inner, 1]
            dt_t = dt[:, t, :].unsqueeze(-1)  # [B, d_inner, 1]
            B_t = B_mat[:, t, :].unsqueeze(1)  # [B, 1, d_state] -> 广播至 d_inner
            C_t = C_mat[:, t, :].unsqueeze(1)  # [B, 1, d_state]

            # 离散化 dA = exp(dt * A), dB = dt * B
            dA = torch.exp(dt_t * A)  # [B, d_inner, d_state]
            dB = dt_t * B_t  # [B, d_inner, d_state]

            # 状态更新: h = dA * h + dB * x_t
            h = dA * h + dB * x_t  # [B, d_inner, d_state]

            # 输出 y = h * C (对 d_state 求和)
            y_t = (h * C_t).sum(dim=-1)  # [B, d_inner]
            y.append(y_t.unsqueeze(1))

        y = torch.cat(y, dim=1)  # [B, L, d_inner]
        y = y * F.silu(z)
        return self.out_proj(y)

class GilbertScanner:
    @staticmethod
    def get_indices(h, w, device):
        indices = []

        def generate_gilbert(x, y, ax, ay, bx, by):
            w_cur, h_cur = abs(ax + ay), abs(bx + by)
            dx, dy = (1 if ax > 0 else -1 if ax < 0 else 0, 1 if ay > 0 else -1 if ay < 0 else 0)
            ux, uy = (1 if bx > 0 else -1 if bx < 0 else 0, 1 if by > 0 else -1 if by < 0 else 0)
            if h_cur == 1:
                for i in range(w_cur):
                    indices.append((x, y))
                    x, y = x + dx, y + dy
                return
            if w_cur == 1:
                for i in range(h_cur):
                    indices.append((x, y))
                    x, y = x + ux, y + uy
                return
            ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
            if 2 * abs(ax2 + ay2) > w_cur:
                if 2 * abs(bx2 + by2) > h_cur:
                    generate_gilbert(x, y, ax2, ay2, bx2, by2)
                    generate_gilbert(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
                    generate_gilbert(x + ax - dx + bx2, y + ay - dy + by2, -ax2, -ay2, bx - bx2, by - by2)
                else:
                    generate_gilbert(x, y, ax2, ay2, bx, by)
                    generate_gilbert(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
            else:
                generate_gilbert(x, y, ax, ay, bx2, by2)
                generate_gilbert(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)

        generate_gilbert(0, 0, h, 0, 0, w)
        flat_idx = [p[0] * w + p[1] for p in indices]
        return torch.tensor(flat_idx, dtype=torch.long, device=device)

class NHSMamba(nn.Module):
    def __init__(self, dim=32, emb=64, threshold=0.5):
        super().__init__()
        self.patch_emb = nn.Conv2d(dim, emb, 3, 3)
        self.inner = S6Core(emb)
        self.outers = nn.ModuleList([S6Core(emb) for _ in range(6)])
        self.gate = nn.Conv3d(emb, 1, 1)
        self.thr = threshold
    def _scan(self, x, axis, mf, mb):
        if axis == 2:
            x = x.permute(0, 2, 1, 3, 4)
        elif axis == 3:
            x = x.permute(0, 3, 1, 2, 4)
        else:
            x = x.permute(0, 4, 1, 2, 3)
        B, L, C, H, W = x.shape
        xs = rearrange(x, 'b l c h w -> (b l) c h w')
        p = self.patch_emb(xs)
        pB, pC, pH, pW = p.shape
        idx = GilbertScanner.get_indices(pH, pW, x.device)
        ps = rearrange(p, 'b c h w -> b (h w) c')[:, idx, :]

        # 内层处理后聚合为 Slice 特征
        pr = self.inner(ps).mean(dim=1).view(B, L, -1)

        # 外层双向 Mamba
        out = mf(pr) + torch.flip(mb(torch.flip(pr, [1])), [1])

        # 还原空间尺寸
        out = out.view(B, L, pC, 1, 1).expand(-1, -1, -1, pH * 3, pW * 3)
        if axis == 2: return out.permute(0, 2, 1, 3, 4)
        if axis == 3: return out.permute(0, 2, 3, 1, 4)
        return out.permute(0, 2, 3, 4, 1)

    def forward(self, x):
        f = self._scan(x, 2, self.outers[0], self.outers[1]) + \
            self._scan(x, 3, self.outers[2], self.outers[3]) + \
            self._scan(x, 4, self.outers[4], self.outers[5])
        h = torch.sigmoid(self.gate(f))
        h_flat = h.view(x.size(0), -1)
        h_norm = (h_flat - h_flat.min(1, True)[0]) / (h_flat.max(1, True)[0] - h_flat.min(1, True)[0] + 1e-8)
        h = h_norm.view_as(h)
        return torch.where(h > self.thr, h, torch.zeros_like(h))

class MultiScaleDWBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        mid = out_ch // 2
        self.p3 = nn.Sequential(nn.Conv3d(in_ch, in_ch, 3, stride, 1, groups=in_ch), nn.Conv3d(in_ch, mid, 1))
        self.p7 = nn.Sequential(nn.Conv3d(in_ch, in_ch, 7, stride, 3, groups=in_ch), nn.Conv3d(in_ch, mid, 1))
        self.bn = nn.BatchNorm3d(out_ch)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, stride),
                                  nn.BatchNorm3d(out_ch)) if stride != 1 or in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.relu(self.bn(torch.cat([self.p3(x), self.p7(x)], dim=1)) + self.skip(x))


class DWEncoder(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, base, 3, 2 ), nn.BatchNorm3d(base), nn.ReLU())
        self.l1 = MultiScaleDWBlock(base, base)
        self.l2 = MultiScaleDWBlock(base, base * 2, 2)
        self.l3 = MultiScaleDWBlock(base * 2, base * 4, 2)
        self.l4 = MultiScaleDWBlock(base * 4, 512, 2)

    def forward(self, x):
        m = self.stem(x)
        v = F.adaptive_avg_pool3d(self.l4(self.l3(self.l2(self.l1(m)))), 1).view(x.size(0), -1)
        return v, m


class GMAblationFusion(nn.Module):
    def __init__(self, map_dim=32, vec_dim=512):
        super().__init__()

        # 全局特征引导决策器：
        # 输入仅为 GM 的 512 维向量，输出为 1 个权重系数，用于动态调节特征强度
        self.global_decisor = nn.Sequential(
            nn.Linear(vec_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()  # 使用 Sigmoid 得到 0-1 之间的权重系数
        )

        # 动态特征提取卷积：
        # 输入通道数修改为 map_dim (32)，因为不再拼接 FA 分支
        self.dynamic_conv = nn.Sequential(
            nn.Conv3d(map_dim, map_dim, kernel_size=3, padding=1),
            nn.BatchNorm3d(map_dim),
            nn.ReLU(inplace=True)
        )

        # 最终特征聚合与压缩
        self.reducer = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(map_dim, 256)
        )

        # 最终拼接全连接层：
        # 输入维度为 256 (压缩后的 map) + 512 (gm_v) = 768
        self.fc = nn.Linear(256 + vec_dim, 512)

    def forward(self, gm_m, gm_h, gm_v):
        # 1. 空间制导：利用 Mamba 生成的热图对特征进行加权
        g_refined = gm_m * gm_h  # [B, 32, 45, 54, 45]

        # 2. 全局引导：计算 GM 全局向量对自身特征的引导权重
        # 输入维度为 [B, 512]
        w_dyn = self.global_decisor(gm_v).view(-1, 1, 1, 1, 1)  # [B, 1, 1, 1, 1]

        # 3. 动态特征提取
        # 输入维度从原来的 64 变为 32
        path_dyn = self.dynamic_conv(g_refined)

        # 4. 加权聚合
        # 在单模态消融中，只有这一条路径
        fused_map = w_dyn * path_dyn

        # 5. 降维与特征拼接
        fused_vec = self.reducer(fused_map)  # [B, 256]
        fused_cat = torch.cat([fused_vec, gm_v], dim=1)  # [B, 256 + 512] = [B, 768]

        return self.fc(fused_cat)  # 输出 512 维，保持与主模型分类器接口一致

class PDModel(nn.Module):
    def __init__(self, num_classes = 3):
        super().__init__()
        self.gm_enc = DWEncoder()
        # self.fa_enc = DWEncoder()
        self.gm_mamba = NHSMamba()
        # self.fa_mamba = NHSMamba()
        self.fusion_nonlinear = nn.Sequential(
            nn.Conv3d(64, 32, 1),
            nn.ReLU(),
            nn.Conv3d(32, 32, 1)
        )
        self.gtp_fusion = GMAblationFusion(32, 512)
        self.reducer = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, fa_img, gm_img):
        # gv, gm = self.gm_enc(gm_img)
        # gh = self.gm_mamba(gm)
        # fused = self.gtp_fusion(gm, gh, gv)
        # return (gv, ), self.classifier(fused)

        gv, gm = self.gm_enc(fa_img)
        gh = self.gm_mamba(gm)
        fused = self.gtp_fusion(gm, gh, gv)
        return (gv, ), self.classifier(fused)

    def get_embeddings(self, gm_img, fa_img):
        gv, gm = self.gm_enc(gm_img)
        fv, fm = self.fa_enc(fa_img)
        gh = self.gm_mamba(gm)
        fh = self.fa_mamba(fm)
        np.save("gm_img.npy", gh.cpu().detach().numpy())
        np.save("fa_img.npy", fh.cpu().detach().numpy())
        print("saved!@!!!!")
        final_vec = self.gtp_fusion(gm, fm, gh, fh, gv, fv)
        return final_vec
    
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PDModel().to(device)
    gm_input = torch.randn(1, 1, 91, 109, 91).to(device)
    fa_input = torch.randn(1, 1, 91, 109, 91).to(device)

    print("测试 PDModel (MS-DWEncoder + NHS-Mamba + Gilbert Scan + GTPFusion)...")
    logits, g_vec, f_vec = model(gm_input, fa_input)
    print(f"推理成功！输出 Logits 形状: {logits.shape}")
    # gtp_fusion = GTPFusion(32, 512).to(device)
    # gm_m = torch.rand(3,32,45,54,45).to(device)
    # fa_m = torch.rand(3,32,45,54,45).to(device)
    # gm_h = torch.rand(3,1,45,54,45).to(device)
    # fa_h = torch.rand(3,1,45,54,45).to(device)
    # gm_v = torch.rand(3,512).to(device)
    # fa_v = torch.rand(3,512).to(device)
    # fused_vec = gtp_fusion(gm_m, fa_m, gm_h, fa_h, gm_v, fa_v)
    # print(fused_vec.shape)
