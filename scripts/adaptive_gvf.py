"""自适应 GVF：按曲线宽度动态分配 GVF 权重。
粗笔画（覆盖）→ GVF 弱；细笔画（勾勒）→ GVF 强。

原理（用户想法）："大笔画打底、小笔画勾勒"。
  - 厚度大 → 该曲线负责覆盖 → GVF 权重小（不被拉到边上）
  - 厚度小 → 该曲线负责勾勒 → GVF 权重大（被拉到边上贴边）

权重函数：w_i = 1/thickness_i，归一化到均值=1（总 GVF 力不变，只是重新分配）。
"""
import torch
import torch.nn.functional as F


def compute_adaptive_gvf_loss(mu_tensor, force_field, thickness, mode='exp', k=100):
    """
    自适应 GVF snake loss：每条曲线的 GVF 权重按厚度分配。

    mode='inverse': w = 1/thickness（极端：细→5×，粗→≈0）
    mode='exp':     w = exp(-k·thickness)（平缓：所有曲线都保留 GVF，细的更多）
    归一化到均值=1（总 GVF 力不变，只是重新分配）。
    """
    if mu_tensor is None or mu_tensor.shape[0] == 0:
        return torch.tensor(0.0, device=force_field.device)

    N_curves = thickness.shape[0]
    steps_per_curve = mu_tensor.shape[0] // N_curves

    if mode == 'inverse':
        inv_t = 1.0 / (thickness + 1e-4)
        w = inv_t / (inv_t.mean() + 1e-8)
        w = w.clamp(max=5.0)
    else:  # exp
        w = torch.exp(-k * thickness)
        w = w / (w.mean() + 1e-8)

    w_expanded = w.repeat_interleave(steps_per_curve)

    mu_grid = (mu_tensor * 2.0 - 1.0).view(1, -1, 1, 2)
    sampled = F.grid_sample(force_field, mu_grid, align_corners=False).squeeze().t()

    dot = (sampled.detach() * mu_tensor).sum(dim=-1)
    return -(w_expanded * dot).mean()
