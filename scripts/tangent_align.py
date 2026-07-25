"""切向-边缘对齐 loss（用户原始想法的正确实现）。

核心：让曲线的切向⊥边缘法向（=切向沿边缘走=法向指向边缘外）。
与 GVF snake loss（平移曲线到边上）本质不同——这个旋转曲线方向、保留覆盖位置。

用法：在 main.py 训练循环中调用（通过 import 注入，不改 main 逻辑）。
"""
import torch
import torch.nn.functional as F


def tangent_edge_align(cp, force_field):
    """
    L = mean( (tangent · F_at_center)² )
      - cp: (N, 4, 2) 控制点，归一化 [0,1]
      - force_field: (1, 2, H, W) GVF 边缘法向力场

    纯旋转 loss：F 在 no_grad 下采样（位置不参与梯度），只有 tangent 有梯度。
    最小化 (tangent·F)² → tangent ⊥ F → 切向沿边缘、法向指向边缘外。
    """
    if cp is None or cp.shape[0] == 0:
        return torch.tensor(0.0, device=force_field.device)

    # 1. 在曲线中心采样力场 F（no_grad → 纯方向指示器，不产生位置梯度）
    with torch.no_grad():
        centers = cp.mean(dim=1)
        grid = (centers * 2.0 - 1.0).view(1, -1, 1, 2)
        F_at = F.grid_sample(force_field, grid, align_corners=False).squeeze().t()  # (N, 2)

    # 2. 曲线切向 = 端到端方向（归一化）—— 有梯度，驱动旋转
    tangent = cp[:, -1] - cp[:, 0]
    tangent = tangent / (tangent.norm(dim=-1, keepdim=True) + 1e-8)

    # 3. 切向-边缘对齐 loss
    dot = (tangent * F_at).sum(dim=-1)
    return (dot ** 2).mean()
