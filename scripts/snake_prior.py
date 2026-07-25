import torch
import torch.nn.functional as F
import math
import cv2
import numpy as np


def l0_smooth(img_tensor, lam=0.02, max_iter=30, beta_ratio=2.0):
    """L0 梯度最小化平滑 (Xu et al. 2011).
    保留强边缘的同时移除低幅度纹理噪声，适合 GVF 前预处理。

    参数:
      img_tensor: (1, 1, H, W) 灰度图
      lam:        L0 正则强度，越大越平滑 (建议 0.005~0.05)
      max_iter:   最大迭代次数
      beta_ratio: beta 倍增系数
    返回:
      smoothed: (1, 1, H, W)
    """
    _, _, H, W = img_tensor.shape
    device = img_tensor.device
    # FFT 分母的拉普拉斯算子
    fy = torch.fft.fftfreq(H, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=device).view(1, -1)
    # ∂x 和 ∂y 的傅里叶域乘子
    otf_dx = (torch.exp(2j * math.pi * fx) - 1.0)  # (1, W)  → broadcast to (H, W)
    otf_dy = (torch.exp(2j * math.pi * fy) - 1.0)  # (H, 1)
    denom_base = otf_dx.abs() ** 2 + otf_dy.abs() ** 2  # |F(∂x)|² + |F(∂y)|²

    S = img_tensor.clone()
    beta = lam * beta_ratio
    beta_max = 1e5
    ft_I = torch.fft.fft2(img_tensor)
    N = 1.0 / float(H * W)

    for it in range(max_iter):
        if beta > beta_max:
            break
        # a. 梯度
        h = S[:, :, :, 1:] - S[:, :, :, :-1]  # (1,1,H,W-1)
        v = S[:, :, 1:, :] - S[:, :, :-1, :]  # (1,1,H-1,W)
        # pad 到 (H,W)
        h = F.pad(h, (1, 0, 0, 0))  # pad left
        v = F.pad(v, (0, 0, 1, 0))  # pad top
        # b. 硬阈值：|g|² < lam/beta → 梯度置零
        g2 = h ** 2 + v ** 2
        mask = (g2 < lam / beta).float()
        h = h * (1.0 - mask)
        v = v * (1.0 - mask)
        # c. FFT 重建
        ft_div = otf_dx * torch.fft.fft2(h) + otf_dy * torch.fft.fft2(v)
        denom = 1.0 + beta * denom_base
        S = torch.fft.ifft2((ft_I + beta * ft_div) / denom.unsqueeze(0).unsqueeze(0)).real
        # d. 增大 beta
        beta *= beta_ratio
    return S


class SnakePrior:
    @staticmethod
    def get_gaussian_kernel(kernel_size=21, sigma=5.0, device='cpu'):
        """生成 2D 高斯核，用于扩大引力场的捕获范围"""
        x_coord = torch.arange(kernel_size)
        x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()
        
        mean = (kernel_size - 1) / 2.0
        variance = sigma ** 2.0
        gaussian_kernel = (1.0 / (2.0 * math.pi * variance)) * torch.exp(
            -torch.sum((xy_grid - mean)**2.0, dim=-1) / (2 * variance)
        )
        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
        return gaussian_kernel.view(1, 1, kernel_size, kernel_size).to(device)

    @staticmethod
    def compute_prior_gradient(target_img_tensor, kernel_size=21, sigma=5.0,
                               normalize='global', l0_lam=0.0):
        """
        接口1：计算全图的先验梯度引力场
        target_img_tensor: 目标图像 (3, H, W)
        返回: force_field (1, 2, H, W) 记录了全图每个像素受到的 (x, y) 轴拉力

        normalize:
          - 'global' (默认): 按全图最大幅值缩放到 [0,1]。保留"远处弱→近处强→边缘脊线处归零"
            的吸引盆地形状，边缘脊线处 |F|→0 形成稳态，点能真正贴边停下。
          - 'unit': 旧行为，逐像素 force/|force|。会把整个边缘带压成恒≈1 的饱和场，
            边缘上不归零 → 无稳态、点被来回推。仅保留用于对比/消融。
          - 'none': 不归一化（原始 ∇E，幅值差异大，需重调 snake_w）。
        """
        device = target_img_tensor.device
        
        # 1. 灰度化提取亮度特征
        if target_img_tensor.dim() == 3 and target_img_tensor.shape[0] == 3:
            gray_img = 0.299 * target_img_tensor[0] + 0.587 * target_img_tensor[1] + 0.114 * target_img_tensor[2]
            gray_img = gray_img.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
        else:
            gray_img = target_img_tensor.unsqueeze(0) if target_img_tensor.dim() == 3 else target_img_tensor

        # 1.5 L0 梯度最小化平滑（去纹理、保留强边缘）
        if l0_lam > 0:
            gray_img = l0_smooth(gray_img, lam=l0_lam)

        # 2. 高斯平滑扩散边缘 (让曲线在远处也能感受到拉力)
        gaussian_k = SnakePrior.get_gaussian_kernel(kernel_size, sigma, device)
        pad = kernel_size // 2
        smoothed_img = F.conv2d(F.pad(gray_img, (pad, pad, pad, pad), mode='replicate'), gaussian_k)
        
        # 3. 提取图像能量场 E = |∇I|^2 (哪里反差大，哪里能量越高)
        sobel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32, device=device).unsqueeze(0) / 8.0
        sobel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32, device=device).unsqueeze(0) / 8.0
        
        Ix = F.conv2d(F.pad(smoothed_img, (1, 1, 1, 1), mode='replicate'), sobel_x)
        Iy = F.conv2d(F.pad(smoothed_img, (1, 1, 1, 1), mode='replicate'), sobel_y)
        edge_energy = Ix**2 + Iy**2
        
        # 4. 计算引力场 V = ∇E (指引曲线向高能量区域爬坡)
        Ex = F.conv2d(F.pad(edge_energy, (1, 1, 1, 1), mode='replicate'), sobel_x)
        Ey = F.conv2d(F.pad(edge_energy, (1, 1, 1, 1), mode='replicate'), sobel_y)
        
        force_field = torch.cat([Ex, Ey], dim=1) # (1, 2, H, W)

        if normalize == 'unit':
            # 旧行为：逐像素单位化。边缘带内恒≈1、边缘上不归零 → 无稳态。
            norm = torch.norm(force_field, dim=1, keepdim=True)
            force_field = force_field / (norm + 1e-5)
        elif normalize == 'global':
            # 保留盆地形状，仅按全局最大幅值缩放到 [0,1]；边缘脊线处自然→0。
            global_max = torch.norm(force_field, dim=1).max()
            force_field = force_field / (global_max + 1e-8)
        # normalize == 'none'：保持原始 ∇E

        return force_field

    @staticmethod
    def compute_loss(mu_tensor, force_field):
        """
        接口2：基于微元坐标计算 Snake 势能 Loss
        mu_tensor: 所有微元的物理中心点集合 (N, 2)
        force_field: 预先计算好的全图引力场 (1, 2, H, W)
        """
        if mu_tensor is None or mu_tensor.shape[0] == 0:
            return torch.tensor(0.0, device=force_field.device)
            
        N = mu_tensor.shape[0]
        
        # 1. 将物理坐标 [0, 1] 映射为 grid_sample 所需的 [-1, 1]
        mu_normalized = mu_tensor * 2.0 - 1.0  
        mu_grid = mu_normalized.view(1, -1, 1, 2) # (1, N, 1, 2)
        
        # 2. 从引力场中“采摘”每个微元当前位置受到的拉力向量
        sampled_forces = F.grid_sample(force_field, mu_grid, align_corners=False) # (1, 2, N, 1)
        sampled_forces = sampled_forces.squeeze().t() # 还原为 (N, 2)
        
        # 3. 核心黑魔法：动能内积 Loss
        # f.detach() 切断引力场的梯度，使其纯粹作为方向指示器。
        # 最小化 (-f * mu) 相当于迫使 mu 向 f 的方向移动。
        loss = -torch.mean(torch.sum(sampled_forces.detach() * mu_tensor, dim=-1))

        return loss

    # ================= 强化 GVF（distance 模式）=================
    @staticmethod
    def compute_edge_distance(target_img_tensor):
        """边缘距离场：每像素到最近边缘的距离（归一化 [0,1]），形状 (1,1,H,W)。
        与 force 场对比：force=∇E 是"近强远弱"；距离场梯度是【单位幅值、恒指向最近边缘】
        → 拉力不随距离衰减，曲线找边更快（强化版，用于测是否能加速收敛）。"""
        device = target_img_tensor.device
        if target_img_tensor.dim() == 3 and target_img_tensor.shape[0] == 3:
            gray = 0.299 * target_img_tensor[0] + 0.587 * target_img_tensor[1] + 0.114 * target_img_tensor[2]
        else:
            gray = target_img_tensor
        g = (gray.detach().cpu().numpy() * 255).astype(np.uint8)
        edges = cv2.Canny(g, 80, 160)
        inv = (edges == 0).astype(np.uint8) * 255        # 边缘=0(目标)，其余=255
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)  # 每像素到最近边缘的距离
        dist = dist / (dist.max() + 1e-8)                  # 归一化 [0,1]
        return torch.from_numpy(dist.astype(np.float32))[None, None].to(device)

    @staticmethod
    def compute_loss_distance(mu_tensor, dist_field):
        """强化 GVF loss：最小化微元到最近边缘的平均距离。
        标量场、单调，梯度单位幅值指向最近边缘 → 无 force 场"远处弱"的衰减，拉力均匀且强。
        注：loss 量级（~0.1-0.5）远大于 force 版（~1e-3），snake_w 需相应调小（如 0.1-1.0）。"""
        if mu_tensor is None or mu_tensor.shape[0] == 0:
            return torch.tensor(0.0, device=dist_field.device)
        mu_grid = (mu_tensor * 2.0 - 1.0).view(1, -1, 1, 2)
        d = F.grid_sample(dist_field, mu_grid, align_corners=False)  # (1,1,N,1)
        return d.mean()