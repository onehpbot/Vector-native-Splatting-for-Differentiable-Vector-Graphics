import torch
import torch.nn as nn
try:
    from gsplat.project_gaussians_2d import project_strokes_2d
    from gsplat.rasterize_strokes import rasterize_strokes
except ImportError:
    print("❌ 无法导入 gsplat！")
    raise

class CUDABezierRenderer(nn.Module):
    def __init__(self, H, W, device, curve_beta=1.0, fine_M=200, steps=32, adaptive=1):
        super().__init__()
        self.H, self.W = H, W
        self.device = device
        self.curve_beta = curve_beta
        self.fine_M = fine_M
        # K：每条曲线离散出的 APG 微元段数（论文 K=32 默认；K+1 个采样 t + 2 端帽）
        self.steps = steps
        # 自适应采样开关（组件消融用）：1=曲率加权逆变换采样（默认），0=均匀采样
        self.adaptive = adaptive
        self.res_tensor = torch.tensor([W, H], dtype=torch.float32, device=device)

    def _adaptive_t(self, cp_batch):
        # (保留原本的自适应 t 计算逻辑)
        N = cp_batch.shape[0]
        if not self.adaptive:
            # 消融：无自适应采样 → 均匀 t
            t = torch.linspace(0.0, 1.0, self.steps + 1, device=self.device)
            return t.view(1, -1, 1).expand(N, -1, -1).contiguous()
        M = self.fine_M
        beta = self.curve_beta
        with torch.no_grad():
            t_fine = torch.linspace(0.0, 1.0, M, device=self.device)
            tt = t_fine.view(1, -1, 1)
            p0 = cp_batch[:, 0:1, :]; p1 = cp_batch[:, 1:2, :]
            p2 = cp_batch[:, 2:3, :]; p3 = cp_batch[:, 3:4, :]
            pts = ((1-tt)**3*p0 + 3*(1-tt)**2*tt*p1 + 3*(1-tt)*tt**2*p2 + tt**3*p3)
            seg = pts[:, 1:, :] - pts[:, :-1, :]
            seg_arc = torch.sqrt(torch.sum(seg**2, dim=-1) + 1e-8)
            a, b = seg[:, :-1, :], seg[:, 1:, :]
            dot = (a * b).sum(-1)
            cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            turn = torch.atan2(cross.abs(), dot)
            turn_v = torch.cat([turn[:, :1], turn, turn[:, -1:]], dim=1)
            turn_seg = 0.5 * (turn_v[:, :-1] + turn_v[:, 1:])
            w = seg_arc * (1.0 + beta * turn_seg)
            cumw = torch.cumsum(w, dim=1)
            total = cumw[:, -1:]
            cost = torch.cat([torch.zeros(N, 1, device=self.device), cumw], dim=1)
            cost = cost / (total + 1e-8)
            q = torch.linspace(0.0, 1.0, self.steps + 1, device=self.device)
            qe = q.view(1, -1).expand(N, -1).contiguous()
            idx = torch.searchsorted(cost, qe, right=True).clamp(1, M - 1)
            i0 = idx - 1
            c0 = cost.gather(1, i0); c1 = cost.gather(1, idx)
            t0 = t_fine[i0];              t1 = t_fine[idx]
            frac = (qe - c0) / (c1 - c0 + 1e-8)
            t_new = (t0 + frac * (t1 - t0)).clamp(0.0, 1.0)
            t_new[:, 0] = 0.0
            t_new[:, -1] = 1.0
        return t_new.view(N, self.steps + 1, 1)

    def forward(self, cp_batch, thickness_batch, color_batch, opacity_batch, tau, sigma_edge,
                edge_offset=0.0, kernel_type=0, blend_mode=0, caps=1):
        # caps: 1=渲染端帽核(默认,SVG round) 0=无端帽(消融,配 SVG butt 导出)
        # kernel_type: 0=VOK 占据核(默认) 1=普通高斯核(σ_v=d/2,组件消融用)
        # blend_mode:  0=VDR 原语级双层混合(默认) 1=splat 级逐核独立混合(组件消融用)
        # (保留原本前向传播的所有代码，包含对 project_strokes_2d 和 rasterize_strokes 的调用)
        # 强制输入对齐到渲染设备（兼容新版 torch 严格的设备检查，防止上游 densify/gvf 产生 CPU 张量）
        cp_batch = cp_batch.to(self.device)
        thickness_batch = thickness_batch.to(self.device)
        color_batch = color_batch.to(self.device)
        opacity_batch = opacity_batch.to(self.device)
        num_curves = cp_batch.shape[0]
        t = self._adaptive_t(cp_batch)
        p0 = cp_batch[:, 0:1, :]
        p1 = cp_batch[:, 1:2, :]
        p2 = cp_batch[:, 2:3, :]
        p3 = cp_batch[:, 3:4, :]

        pts = (1-t)**3 * p0 + 3*(1-t)**2 * t * p1 + 3*(1-t)*t**2 * p2 + t**3 * p3
        pts_left = pts[:, :-1, :]
        pts_right = pts[:, 1:, :]
        mus = (pts_left + pts_right) / 2.0

        # 边缘偏移：将 APG 中心从曲线中线移到边界（法向量反方向）
        if edge_offset != 0.0:
            AB_n = pts_right - pts_left  # (N, steps, 2) in [0,1]
            L_n = torch.sqrt(torch.sum(AB_n**2, dim=-1, keepdim=True) + 1e-8)
            tang_n = AB_n / L_n
            normals = torch.stack([-tang_n[..., 1], tang_n[..., 0]], dim=-1)  # 法向
            shift = normals * (thickness_batch.unsqueeze(1).unsqueeze(1) * edge_offset)
            mus = mus - shift  # 反法向偏移：贴到边界

        pts_px = pts * self.res_tensor
        pts_left_px = pts_px[:, :-1, :]
        pts_right_px = pts_px[:, 1:, :]
        AB_px = pts_right_px - pts_left_px
        L_px = torch.sqrt(torch.sum(AB_px**2, dim=-1, keepdim=True) + 1e-8)
        tangents = AB_px / L_px

        T_left = torch.cat([tangents[:, 0:1, :], tangents[:, :-1, :]], dim=1)
        T_right = torch.cat([tangents[:, 1:, :], tangents[:, -1:, :]], dim=1)
        cos_prev = torch.sum(tangents * T_left, dim=-1, keepdim=True)
        cos_next = torch.sum(tangents * T_right, dim=-1, keepdim=True)
        cos_theta = torch.clamp(torch.min(cos_prev, cos_next), -1.0, 1.0)

        curvature_penalty = 1.0 - cos_theta
        overlap_ratio = 0.10 + 1.0 * curvature_penalty
        sigma_x_px = (L_px / 2.0) * (1.0 + overlap_ratio)

        N_rect = num_curves * self.steps
        means2d_rect = (mus.reshape(N_rect, 2) * 2.0 - 1.0)
        tangents_rect = tangents.reshape(N_rect, 2)
        sigma_x_rect = sigma_x_px.reshape(N_rect, 1)
        thickness_px = thickness_batch * self.W
        thicknesses_rect = thickness_px.view(-1, 1, 1).expand(-1, self.steps, 1).reshape(N_rect, 1)

        colors_rect = color_batch.view(-1, 1, 3).expand(-1, self.steps, 3).reshape(N_rect, 3)
        opacity_rect = opacity_batch.view(-1, 1, 1).expand(-1, self.steps, 1).reshape(N_rect, 1)
        types_rect = torch.zeros((N_rect, 1), dtype=torch.int32, device=self.device)
        z_order_ids = torch.arange(num_curves - 1, -1, -1, dtype=torch.int32, device=self.device)
        curve_ids_rect = z_order_ids.view(-1, 1, 1).expand(-1, self.steps, 1).reshape(N_rect, 1)

        if caps:
            t_caps = torch.tensor([0.0, 1.0], device=self.device).view(1, -1, 1)
            caps_mu = (1-t_caps)**3 * p0 + 3*(1-t_caps)**2 * t_caps * p1 + 3*(1-t_caps)*t_caps**2 * p2 + t_caps**3 * p3
            dp_caps = 3*(1-t_caps)**2 * (p1 - p0) + 6*(1-t_caps)*t_caps * (p2 - p1) + 3*t_caps**2 * (p3 - p2)
            if edge_offset != 0.0:
                dp_caps_n = torch.sqrt(torch.sum(dp_caps**2, dim=-1, keepdim=True) + 1e-8)
                caps_tang_n = dp_caps / dp_caps_n
                caps_normals = torch.stack([-caps_tang_n[..., 1], caps_tang_n[..., 0]], dim=-1)
                caps_shift = caps_normals * (thickness_batch.unsqueeze(1).unsqueeze(1) * edge_offset)
                caps_mu = caps_mu - caps_shift
            dp_caps_px = dp_caps * self.res_tensor
            dp_caps_norm = torch.sqrt(torch.sum(dp_caps_px**2, dim=-1, keepdim=True) + 1e-8)
            caps_tangents = dp_caps_px / dp_caps_norm

            N_caps = num_curves * 2
            means2d_caps = (caps_mu.reshape(N_caps, 2) * 2.0 - 1.0)
            tangents_caps = caps_tangents.reshape(N_caps, 2)
            sigma_x_caps = torch.zeros((N_caps, 1), device=self.device)
            thicknesses_caps = thickness_px.view(-1, 1, 1).expand(-1, 2, 1).reshape(N_caps, 1)
            colors_caps = color_batch.view(-1, 1, 3).expand(-1, 2, 3).reshape(N_caps, 3)
            opacity_caps = opacity_batch.view(-1, 1, 1).expand(-1, 2, 1).reshape(N_caps, 1)
            types_caps = torch.ones((N_caps, 1), dtype=torch.int32, device=self.device)
            curve_ids_caps = z_order_ids.view(-1, 1, 1).expand(-1, 2, 1).reshape(N_caps, 1)

            means2d = torch.cat([means2d_rect, means2d_caps], dim=0)
            means2d = means2d.to(self.device)
            tangents_all = torch.cat([tangents_rect, tangents_caps], dim=0)
            sigma_x_all = torch.cat([sigma_x_rect, sigma_x_caps], dim=0)
            thicknesses_all = torch.cat([thicknesses_rect, thicknesses_caps], dim=0)
            colors_all = torch.cat([colors_rect, colors_caps], dim=0)
            opacities_all = torch.cat([opacity_rect, opacity_caps], dim=0).view(-1)
            primitive_types = torch.cat([types_rect, types_caps], dim=0)
            curve_ids = torch.cat([curve_ids_rect, curve_ids_caps], dim=0)

        else:
            # 消融：无端帽 —— 只渲染 K 个矩形微元（SVG 导出同步用 butt linecap）
            means2d = means2d_rect
            tangents_all = tangents_rect
            sigma_x_all = sigma_x_rect
            thicknesses_all = thicknesses_rect
            colors_all = colors_rect
            opacities_all = opacity_rect.view(-1)
            primitive_types = types_rect
            curve_ids = curve_ids_rect

        mu_tensor = mus.reshape(N_rect, 2)
        sigma_edge_px = sigma_edge * self.W

        BLOCK_X, BLOCK_Y = 16, 16
        tile_bounds = ((self.W + BLOCK_X - 1) // BLOCK_X, (self.H + BLOCK_Y - 1) // BLOCK_Y, 1)

        xys, depths, radii, num_tiles_hit = project_strokes_2d(
            means2d, tangents_all, sigma_x_all, thicknesses_all,
            primitive_types, curve_ids, sigma_edge_px, self.H, self.W, tile_bounds,
            kernel_type=kernel_type)

        background = torch.ones(3, dtype=torch.float32, device=self.device)
        final_rgb = rasterize_strokes(
            xys, depths, radii, num_tiles_hit,
            means2d, tangents_all, sigma_x_all, thicknesses_all, colors_all,
            primitive_types, curve_ids, sigma_edge_px,
            self.H, self.W, BLOCK_H=BLOCK_Y, BLOCK_W=BLOCK_X,
            background=background, opacities=opacities_all,
            kernel_type=kernel_type, blend_mode=blend_mode)

        return final_rgb, mu_tensor