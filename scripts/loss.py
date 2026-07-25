import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import kornia

def gaussian(window_size, sigma):
    """生成 1D 高斯核"""
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    """生成用于 SSIM 计算的 2D 高斯窗口"""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    """底层 SSIM 计算逻辑"""
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class ImageReconstructionLoss(nn.Module):
    def __init__(self, l1_weight=0.0, l2_weight=0.0, ssim_weight=0.0, window_size=11,
                 blur_sigma=0.0, blur_mode='gaussian'):
        """
        组合损失函数接口。
          blur_sigma: 滤波强度控制参数，>0 时对 GT 做模糊再算 loss（建议 1~3）。
          blur_mode:  'gaussian' → 高斯低通（平滑去噪）
                     'median'   → 中值滤波（保边缘去纹理）
                     'bilateral'→ 双边滤波（保边缘可微，kornia）
        """
        super(ImageReconstructionLoss, self).__init__()
        self.l1_w = l1_weight
        self.l2_w = l2_weight
        self.ssim_w = ssim_weight
        self.blur_sigma = blur_sigma
        self.blur_mode = blur_mode
        self.edge_weight = None  # (H,W) 边缘权重图
        self._cached_key = None  # 缓存键：(blur_sigma, blur_mode)
        self._cached_blurred_target = None  # 缓存：模糊后的 GT

        self.window_size = window_size
        self.channel = 3
        self.register_buffer("window", create_window(window_size, self.channel))

    def _to_bchw(self, img):
        """统一转 (B, C, H, W)，返回 (tensor, was_3d)"""
        if img.dim() == 3 and img.size(-1) == 3:
            return img.unsqueeze(0).permute(0, 3, 1, 2), True
        return img, False

    def _to_original(self, img, was_3d):
        """转回原格式"""
        if was_3d:
            return img.squeeze(0).permute(1, 2, 0)
        return img

    def _blur_gaussian(self, img_b):
        """高斯低通滤波：加权平均，平滑纹理噪声。"""
        from torchvision.transforms.functional import gaussian_blur
        k = 2 * int(2 * self.blur_sigma) + 1
        return gaussian_blur(img_b, k, self.blur_sigma)

    def _blur_median(self, img_b):
        """中值滤波：邻域取中值，保边缘、去椒盐噪声/纹理。"""
        k = 2 * int(2 * self.blur_sigma) + 1
        B, C, H, W = img_b.shape
        pad = k // 2
        patches = F.unfold(img_b, kernel_size=k, padding=pad)  # (B, C*k², H*W)
        patches = patches.view(B, C, k * k, H * W)
        blurred = patches.median(dim=2).values
        return blurred.view(B, C, H, W)

    def _blur_bilateral(self, img_b):
        """可微双边滤波：空间邻近 + 颜色相似 联合加权，保边缘且端到端可微。"""
        k = 2 * int(2 * self.blur_sigma) + 1
        B = img_b.shape[0]
        # sigma_color: [B], sigma_space: [B, 2] (H/W 各一)
        kernel_size = (5, 5) 
        sigma_color = 0.5 
        sigma_space = (5.0, 5.0)
        sc = torch.full((B,), self.blur_sigma * 0.1, device=img_b.device, dtype=img_b.dtype)
        ss = torch.full((B, 2), self.blur_sigma, device=img_b.device, dtype=img_b.dtype)
        return kornia.filters.bilateral_blur(
            img_b, kernel_size, sigma_color, sigma_space,
            border_type='reflect', color_distance_type='l1'
        )

    def _blur(self, img):
        """调度器：按 blur_mode 选择滤波器。"""
        if self.blur_sigma <= 0:
            return img
        img_b, was_3d = self._to_bchw(img)
        if self.blur_mode == 'median':
            blurred = self._blur_median(img_b)
        elif self.blur_mode == 'bilateral':
            blurred = self._blur_bilateral(img_b)
        else:  # 'gaussian'
            blurred = self._blur_gaussian(img_b)
        return self._to_original(blurred, was_3d)

    def forward(self, pred, target):
        """
        pred, target: 支持 (H, W, C) 或 (B, C, H, W) 格式的张量
        """
        total_loss = 0.0
        w = self.edge_weight  # (H,W) or None

        # 模糊 GT（缓存，只在 blur_sigma 或 blur_mode 变化时重算）
        if self.blur_sigma > 0:
            cur_key = (self.blur_sigma, self.blur_mode)
            if self._cached_key != cur_key or self._cached_blurred_target is None:
                self._cached_blurred_target = self._blur(target)
                self._cached_key = cur_key
            target = self._cached_blurred_target

        # 1. 计算 L1 和 L2 Loss
        if self.l1_w > 0:
            if w is not None:
                w3 = w.unsqueeze(-1)
                total_loss += self.l1_w * (w3 * (pred - target).abs()).mean()
            else:
                total_loss += self.l1_w * F.l1_loss(pred, target)

        if self.l2_w > 0:
            if w is not None:
                w3 = w.unsqueeze(-1)
                total_loss += self.l2_w * (w3 * (pred - target).pow(2)).mean()
            else:
                total_loss += self.l2_w * F.mse_loss(pred, target)

        # 2. 计算 SSIM Loss
        if self.ssim_w > 0:
            if pred.dim() == 3 and pred.size(-1) == 3:
                pred_ssim = pred.unsqueeze(0).permute(0, 3, 1, 2)
                target_ssim = target.unsqueeze(0).permute(0, 3, 1, 2)
            else:
                pred_ssim = pred
                target_ssim = target

            ssim_val = _ssim(pred_ssim, target_ssim, self.window, self.window_size, self.channel)
            total_loss += self.ssim_w * (1.0 - ssim_val)

        return total_loss