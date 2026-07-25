"""诊断实验：圆 + 100 条随机曲线，看纯 GVF loss（无渲染 loss）能把曲线拉成什么样。

3 种条件对比：
  - render only：渲染 loss 驱动覆盖（曲线覆盖圆）
  - GVF only：纯 snake loss（曲线被拉到边上）
  - render + GVF：两者组合

跑法：cd scripts && PYTHONPATH=.. python diag_gvf_only.py
"""
import torch, torch.nn as nn, numpy as np, os, sys
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
sys.path.insert(0, os.path.dirname(__file__))
from renderer import CUDABezierRenderer
from snake_prior import SnakePrior
from model import MultiCurveFitter

device = torch.device('cuda')
H = W = 256
N_CURVES = 100

# 合成圆
img = np.ones((H, W, 3), dtype=np.float32)
yy, xx = np.mgrid[0:H, 0:W]
img[((xx - 128)**2 + (yy - 128)**2) <= 80**2] = 0.15
target = torch.from_numpy(img).permute(2, 0, 1).to(device)
target_hwc = target.permute(1, 2, 0)
force_field = SnakePrior.compute_prior_gradient(target, kernel_size=25, sigma=8.0, normalize='unit')
renderer = CUDABezierRenderer(H, W, device)

def run_diag(loss_fn, lr=0.01, steps=200):
    fitter = MultiCurveFitter(num_curves=N_CURVES, w_max=0.05).to(device)
    opt = torch.optim.Adam(fitter.parameters(), lr=lr)
    frames = []
    for step in range(steps + 1):
        cp, thick, color, op = fitter.get_params()
        rendered, mu = renderer(cp, thick, color, op, 0.0, 0.002)
        if step % 20 == 0:
            frames.append(rendered.detach().cpu().numpy())
        if step < steps:
            opt.zero_grad()
            loss = loss_fn(fitter.cp, mu, rendered)
            loss.backward()
            opt.step()
    return frames

conditions = [
    ('render only', lambda cp, mu, r: torch.nn.functional.mse_loss(r, target_hwc)),
    ('GVF only', lambda cp, mu, r: SnakePrior.compute_loss(mu, force_field)),
    ('render + GVF', lambda cp, mu, r: torch.nn.functional.mse_loss(r, target_hwc) + 0.5 * SnakePrior.compute_loss(mu, force_field)),
]

# GVF only 用更高 lr（mean 把梯度稀释了 N*32 倍）
lrs = [0.01, 1.0, 0.01]

all_frames = []
for idx, (label, fn) in enumerate(conditions):
    print(f'running: {label} (lr={lrs[idx]})...')
    frames = run_diag(fn, lr=lrs[idx], steps=200)
    all_frames.append((label, frames))

# 画图：3 行 × 11 列（step 0,20,40,...,200）
sample_steps = list(range(0, 201, 20))
fig, axes = plt.subplots(3, len(sample_steps), figsize=(26, 8))
for row, (label, frames) in enumerate(all_frames):
    for col, frame in enumerate(frames):
        ax = axes[row][col]
        ax.imshow(frame, extent=[0, W, H, 0])
        ax.add_patch(Circle((128, 128), 80, fill=False, edgecolor='lime', lw=1.5, ls='--'))
        if row == 0: ax.set_title(f'step {sample_steps[col]}', fontsize=9)
        ax.axis('off')
    axes[row][0].set_ylabel(label, fontsize=11, rotation=0, labelpad=60, va='center')
fig.suptitle(f'Circle + {N_CURVES} random curves: render only vs GVF only vs combined (200 steps)', fontsize=13)
plt.tight_layout()
out = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', '_diag_gvf_only.png'))
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'saved: {out}')
