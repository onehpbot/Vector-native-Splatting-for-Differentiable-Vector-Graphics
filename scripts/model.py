import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import numpy as np
from scipy import ndimage

def uniform_init(num_curves, device, length=0.03):
    """均匀网格初始化：小线条均匀分布在 [0,1]² 上，随机角度。"""
    import math
    cols = max(1, int(math.sqrt(num_curves)))
    rows = (num_curves + cols - 1) // cols
    positions = []
    for r in range(rows):
        for c in range(cols):
            if len(positions) >= num_curves:
                break
            positions.append([(c + 0.5) / cols, (r + 0.5) / rows])
    centers = torch.tensor(positions[:num_curves], dtype=torch.float32, device=device)
    angles = torch.rand(num_curves, device=device) * math.pi
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    half, sixth = length / 2, length / 6
    cp = torch.stack([centers - half * dirs, centers - sixth * dirs,
                      centers + sixth * dirs, centers + half * dirs], dim=1)
    return cp


def gvf_init(num_curves, force_field, device, length=0.03):
    """GVF 引导初始化：在边缘力场幅度峰值处放曲线，沿 GVF 力场切向定向。
    力场幅度大的区域=强边缘梯度变化区，曲线落在此处并沿边缘切向铺开。

    参数:
      num_curves:  初始曲线数
      force_field: (1, 2, H, W) GVF 力场，通道0=Ex、1=Ey
      device:      torch 设备
      length:      初始曲线长度（归一化）
    """
    F_np = force_field.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()  # (H,W,2)
    H, W = F_np.shape[:2]
    # importance = 力场幅度（接近强边缘区大）
    mag = np.sqrt(F_np[..., 0] ** 2 + F_np[..., 1] ** 2)
    thr = max(float(np.quantile(mag, 0.90)), float(mag.mean()) * 1.5)
    mask = mag > thr
    labeled, n_cc = ndimage.label(mask)
    if n_cc > 0:
        sizes = ndimage.sum(mag, labeled, range(1, n_cc + 1))
        order = np.argsort(sizes)[::-1]

    cp_list = []
    for i in range(num_curves):
        if n_cc > 0:
            rid = order[i % n_cc] + 1
            ys, xs = np.where(labeled == rid)
            cy, cx = float(ys.mean()), float(xs.mean())
        else:
            cy, cx = float(np.random.rand() * H), float(np.random.rand() * W)
        nx, ny = cx / W, cy / H
        # 沿 GVF 力场切向定向（边缘切向 = 力场法向的垂直方向）
        xi_c = int(min(max(cx, 0.0), W - 1)); yi_c = int(min(max(cy, 0.0), H - 1))
        fx, fy = float(F_np[yi_c, xi_c, 0]), float(F_np[yi_c, xi_c, 1])
        fn = math.hypot(fx, fy)
        if fn > 1e-3:
            dx, dy = -fy / fn, fx / fn
        else:
            dx, dy = math.cos(math.pi / 4.0), math.sin(math.pi / 4.0)
        sx, sy = nx, ny
        ex, ey = sx + length * dx, sy + length * dy
        cp_list.append([[sx, sy],
                        [sx + (ex - sx) / 3, sy + (ey - sy) / 3],
                        [sx + 2 * (ex - sx) / 3, sy + 2 * (ey - sy) / 3],
                        [ex, ey]])
    return torch.tensor(cp_list, dtype=torch.float32, device=device)


class MultiCurveFitter(nn.Module):
    def __init__(self, num_curves=10, w_max=0.01):
        super().__init__()
        self.num_curves = num_curves
        self.w_max = w_max
        
        _start = torch.rand(num_curves, 2) * 0.85 + 0.05
        _theta = torch.full((num_curves,), math.pi / 4.0) 
        _length = torch.full((num_curves,), 0.03)
        _dir = torch.stack([torch.cos(_theta), torch.sin(_theta)], dim=1)
        _end = _start + _length.unsqueeze(1) * _dir
        _p0 = _start
        _p3 = _end
        _p1 = _start + (_end - _start) * (1.0 / 3.0)
        _p2 = _start + (_end - _start) * (2.0 / 3.0)
        
        self.cp = nn.Parameter(torch.stack([_p0, _p1, _p2, _p3], dim=1))
        self.raw_thickness = nn.Parameter(torch.ones(num_curves) * math.log(math.exp(0.005) - 1))
        self.raw_color = nn.Parameter(torch.randn(num_curves, 3) * 2.0)
        self.raw_opacity = nn.Parameter(torch.full((num_curves,), math.log(0.9 / 0.1)))

    def get_params(self):
        return self.cp, F.softplus(self.raw_thickness), torch.sigmoid(self.raw_color), torch.sigmoid(self.raw_opacity)

    def width_reg(self):
        return (F.relu(F.softplus(self.raw_thickness) - self.w_max) ** 2).mean()

    def length_reg(self):
        """曲线长度正则：惩罚控制点折线总长，拉短拉直曲线。"""
        seg1 = (self.cp[:, 1] - self.cp[:, 0]).norm(dim=-1)  # (N,)
        seg2 = (self.cp[:, 2] - self.cp[:, 1]).norm(dim=-1)
        seg3 = (self.cp[:, 3] - self.cp[:, 2]).norm(dim=-1)
        length = seg1 + seg2 + seg3  # (N,)
        return length.mean()

    def smoothness_reg(self):
        """曲率/平滑正则：惩罚相邻段夹角（防急弯）。"""
        v1 = self.cp[:, 1] - self.cp[:, 0]  # (N, 2)
        v2 = self.cp[:, 2] - self.cp[:, 1]
        v3 = self.cp[:, 3] - self.cp[:, 2]
        def cos_angle(a, b):
            na = a.norm(dim=-1, keepdim=True) + 1e-8
            nb = b.norm(dim=-1, keepdim=True) + 1e-8
            return (a * b).sum(dim=-1) / (na.squeeze(-1) * nb.squeeze(-1) + 1e-8)
        turn = (1.0 - cos_angle(v1, v2)) + (1.0 - cos_angle(v2, v3))  # (N,)
        return turn.mean()

    def opacity_bin_reg(self):
        """opacity 二值化正则：L = mean(o * (1-o))。
        o=0.5 时最大（0.25）、o=0 或 1 时为零 → 逼曲线要么覆盖、要么消失。
        消除半透明中间态 → 避免半透明曲线叠加产生颜色噪声/伪影。"""
        o = torch.sigmoid(self.raw_opacity)
        return (o * (1.0 - o)).mean()

    def overlap_reg(self, min_dist=0.02):
        """曲线质心两两排斥：质心距离 < min_dist 时惩罚。
        防止曲线扎堆、强制均匀分布 → 提高覆盖效率。
        用 KD-tree 找近邻对（O(N log N)），只惩罚最近的几个邻居。"""
        N = self.cp.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=self.cp.device)
        centers = self.cp.mean(dim=1)  # (N, 2) 归一化 [0,1]
        # KD-tree 找近邻（no_grad，只做位置查询）
        with torch.no_grad():
            from scipy.spatial import cKDTree
            centers_np = centers.detach().cpu().numpy()
            tree = cKDTree(centers_np)
            k = min(6, N)
            _, idx = tree.query(centers_np, k=k)  # (N, k)，第0列是自己
        # 对每个曲线的 k-1 个邻居计算排斥
        pi = torch.arange(N, device=self.cp.device).repeat_interleave(k - 1)
        pj = torch.tensor(idx[:, 1:].flatten(), device=self.cp.device)
        diff = centers[pi] - centers[pj]  # (N*(k-1), 2)
        dist = diff.norm(dim=-1)  # (N*(k-1),)
        # 软排斥：距离 < min_dist 时惩罚（越近惩罚越大）
        penalty = F.relu(min_dist - dist) ** 2
        return penalty.mean()

def prune_by_opacity_threshold(fitter, tau_opacity):
    with torch.no_grad():
        opacity = torch.sigmoid(fitter.raw_opacity.detach())
        N = opacity.shape[0]
        keep = opacity >= tau_opacity
        if keep.sum() < 8:
            _, idx = torch.topk(opacity, 8, largest=True)
            keep = torch.zeros(N, dtype=torch.bool, device=opacity.device)
            keep[idx] = True
        return keep, N - keep.sum().item()

def sample_new_curves(err, target, n_new, device, force_field=None, thin_min=0.002, thin_max=0.008):
    H, W = err.shape
    err_np = err.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()
    # GVF 力场（可选）：用于把新曲线沿局部边缘切向定向。force_field: (1,2,H,W)，通道0=Ex、1=Ey。
    F_np = None
    if force_field is not None:
        F_np = force_field.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()  # (H,W,2)
    thr = max(float(np.quantile(err_np, 0.90)), float(err_np.mean()) * 1.5)
    mask = err_np > thr
    labeled, n_cc = ndimage.label(mask)
    if n_cc > 0:
        sizes = ndimage.sum(err_np, labeled, range(1, n_cc + 1))
        order = np.argsort(sizes)[::-1]
        
    cp_list, thick_list, col_list = [], [], []
    for i in range(n_new):
        if n_cc > 0:
            rid = order[i % n_cc] + 1
            ys, xs = np.where(labeled == rid)
            cy, cx = float(ys.mean()), float(xs.mean())
        else:
            cy, cx = float(np.random.rand() * H), float(np.random.rand() * W)
            
        r = 6
        y0, y1 = max(0, int(cy - r)), min(H, int(cy + r))
        x0, x1 = max(0, int(cx - r)), min(W, int(cx + r))
        nx, ny = cx / W, cy / H
        
        length = 0.03
        # 默认 45°；若提供 GVF 力场，则沿局部边缘切向（⊥力场法向）定向，让新笔画贴边
        dx, dy = math.cos(math.pi / 4.0), math.sin(math.pi / 4.0)
        if F_np is not None:
            xi_c = int(min(max(cx, 0.0), W - 1)); yi_c = int(min(max(cy, 0.0), H - 1))
            fx, fy = float(F_np[yi_c, xi_c, 0]), float(F_np[yi_c, xi_c, 1])
            fn = math.hypot(fx, fy)
            if fn > 1e-3:
                dx, dy = -fy / fn, fx / fn  # 边缘切向 = 力场法向的垂直方向
        sx, sy = nx, ny
        ex, ey = sx + length * dx, sy + length * dy
        
        cp_list.append([[sx, sy], [sx + (ex-sx)/3, sy + (ey-sy)/3], [sx + 2*(ex-sx)/3, sy + 2*(ey-sy)/3], [ex, ey]])
        thick_list.append(float(np.random.uniform(thin_min, thin_max)))
        col_list.append(tgt_np[y0:y1, x0:x1].reshape(-1, 3).mean(0))
        
    new_cp = torch.from_numpy(np.array(cp_list, dtype=np.float32)).to(device)
    new_raw_thick = torch.log(torch.expm1(torch.tensor(thick_list, dtype=torch.float32, device=device).clamp(min=1e-4)))
    new_raw_col = torch.log(torch.from_numpy(np.stack(col_list).astype(np.float32)).to(device).clamp(0.02, 0.98) / (1 - torch.from_numpy(np.stack(col_list).astype(np.float32)).to(device).clamp(0.02, 0.98)))
    new_raw_op = torch.full((n_new,), math.log(0.7 / 0.3), device=device)
    return new_cp, new_raw_thick, new_raw_col, new_raw_op

def prune_redundant(fitter, keep_mask, dist_thresh=0.015, cos_thresh=0.9):
    """在 keep_mask 保留的曲线中，找【法向相似 + 端点邻近】的冗余对，
    剪掉每对中 opacity 较低的（保留质量更好的）。返回 (更新后的 keep_mask, 剪掉数)。
    这是法向量在拓扑决策中的直接利用——渲染 loss 看不出冗余，法向能。"""
    with torch.no_grad():
        idx = torch.where(keep_mask)[0]
        M = len(idx)
        if M < 2:
            return keep_mask, 0
        cp = fitter.cp.data[idx].cpu().numpy()
        op = torch.sigmoid(fitter.raw_opacity.data[idx]).cpu().numpy()
        if op.ndim > 1:
            op = op.mean(axis=1)
        starts = cp[:, 0, :]; ends = cp[:, -1, :]
        tan = ends - starts
        tan = tan / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-8)
        centers = (starts + ends) / 2
        from scipy.spatial import cKDTree
        tree = cKDTree(centers)
        pairs = tree.query_pairs(r=dist_thresh)
        to_remove = set()
        for i, j in pairs:
            if abs(float(np.dot(tan[i], tan[j]))) > cos_thresh:
                if op[i] < op[j]:
                    to_remove.add(i)
                else:
                    to_remove.add(j)
        for li in to_remove:
            keep_mask[idx[li]] = False
        return keep_mask, len(to_remove)


def apply_resize(fitter, keep_mask, new_cp, new_raw_thick, new_raw_col, new_raw_op):
    with torch.no_grad():
        cp, rt, rc, ro = fitter.cp.data[keep_mask], fitter.raw_thickness.data[keep_mask], fitter.raw_color.data[keep_mask], fitter.raw_opacity.data[keep_mask]
        fitter.cp = nn.Parameter(torch.cat([cp, new_cp], 0))
        fitter.raw_thickness = nn.Parameter(torch.cat([rt, new_raw_thick], 0))
        fitter.raw_color = nn.Parameter(torch.cat([rc, new_raw_col], 0))
        fitter.raw_opacity = nn.Parameter(torch.cat([ro, new_raw_op], 0))
        fitter.num_curves = fitter.cp.shape[0]

def make_optimizer(fitter, lr):
    """BS-matched per-parameter LR: cp=lr×0.02, color/lr=lr×1.0, opacity=lr×1.0.
    BS 控制点学习慢 50× → 防止高频抖动 → 线条更平滑。"""
    return optim.Adam([
        {'params': fitter.cp, 'lr': lr},
        {'params': fitter.raw_thickness, 'lr': lr},
        {'params': fitter.raw_color, 'lr': lr},
        {'params': fitter.raw_opacity, 'lr': lr},
    ])