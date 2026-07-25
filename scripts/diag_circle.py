"""诊断实验 v3：圆 + 1 条曲线，100 步，4 种条件。
看渲染loss能否拉扯曲线覆盖圆、GVF能否旋转贴合、两者组合能否完美贴合。

跑法：cd scripts && PYTHONPATH=.. python diag_circle.py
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

# 合成圆
img = np.ones((H, W, 3), dtype=np.float32)
yy, xx = np.mgrid[0:H, 0:W]
img[((xx - 128)**2 + (yy - 128)**2) <= 80**2] = 0.15
target = torch.from_numpy(img).permute(2, 0, 1).to(device)
target_hwc = target.permute(1, 2, 0)

force_field = SnakePrior.compute_prior_gradient(target, kernel_size=25, sigma=8.0, normalize='unit')
renderer = CUDABezierRenderer(H, W, device)

# 初始曲线：圆右边界处，水平（径向=方向错）
cp_init = torch.tensor([[[0.79, 0.50], [0.76, 0.50], [0.73, 0.50], [0.70, 0.50]]],
                        dtype=torch.float32, device=device)
raw_thick_init = float(np.log(np.exp(0.03) - 1))

def run_diag(loss_fn, lr=0.02, steps=100):
    fitter = MultiCurveFitter(num_curves=1, w_max=0.1).to(device)
    fitter.cp = nn.Parameter(cp_init.clone())
    fitter.raw_thickness = nn.Parameter(torch.tensor([raw_thick_init], device=device))
    fitter.raw_color = nn.Parameter(torch.tensor([[0.15, 0.15, 0.15]], device=device))
    fitter.raw_opacity = nn.Parameter(torch.tensor([3.0], device=device))
    opt = torch.optim.Adam(fitter.parameters(), lr=lr)
    frames, info = [], []
    for step in range(steps + 1):
        cp, thick, color, op = fitter.get_params()
        rendered, mu = renderer(cp, thick, color, op, 0.0, 0.002)
        frames.append(rendered.detach().cpu().numpy())
        tan = (cp[0,-1] - cp[0,0]).detach().cpu().numpy()
        angle = np.degrees(np.arctan2(tan[1], tan[0]))
        length = float(np.linalg.norm(tan))
        info.append((angle, length))
        if step < steps:
            opt.zero_grad()
            loss = loss_fn(fitter.cp, mu, rendered)
            loss.backward()
            opt.step()
    return frames, info

# 4 种条件
conditions = [
    ('baseline\n(render only)', lambda cp, mu, r: torch.nn.functional.mse_loss(r, target_hwc), 0.02),
    ('GVF only\n(rotate)', lambda cp, mu, r: SnakePrior.compute_loss(mu, force_field), 0.05),
    ('render+GVF\n(combo)', lambda cp, mu, r: torch.nn.functional.mse_loss(r, target_hwc) + 0.5 * SnakePrior.compute_loss(mu, force_field), 0.02),
    ('render+GVF\n(combo strong)', lambda cp, mu, r: torch.nn.functional.mse_loss(r, target_hwc) + 2.0 * SnakePrior.compute_loss(mu, force_field), 0.02),
]

all_results = []
for label, loss_fn, lr in conditions:
    print(f'running: {label.strip()}...')
    frames, info = run_diag(loss_fn, lr=lr, steps=100)
    all_results.append((label, frames, info))

# 打印角度+长度变化
print(f'\n{"":>5} | {"baseline":>20} | {"GVF only":>20} | {"combo(0.5)":>20} | {"combo(2.0)":>20}')
print(f'{"step":>5} | {"angle  length":>20} | {"angle  length":>20} | {"angle  length":>20} | {"angle  length":>20}')
for s in [0, 5, 10, 20, 50, 100]:
    parts = [f'{s:>5}']
    for _, _, info in all_results:
        a, l = info[s]
        parts.append(f'{a:>+7.1f}° {l:.4f}')
    print(' | '.join(parts))
print('(angle: 180=水平/径向, ±90=竖直/沿圆周; length: 越大=曲线越长)')

# 画图：4 行 × 8 列（采样 0,2,5,10,20,50,80,100）
sample = [0, 2, 5, 10, 20, 50, 80, 100]
fig, axes = plt.subplots(4, len(sample), figsize=(22, 11))
for row, (label, frames, _) in enumerate(all_results):
    for col, step in enumerate(sample):
        ax = axes[row][col]
        ax.imshow(frames[step], extent=[0, W, H, 0])
        ax.add_patch(Circle((128, 128), 80, fill=False, edgecolor='lime', lw=1.5, ls='--'))
        if row == 0: ax.set_title(f'step {step}', fontsize=10)
        ax.axis('off')
    axes[row][0].set_ylabel(label, fontsize=10, rotation=0, labelpad=70, va='center')
fig.suptitle('1 curve + circle: 100 steps, 4 conditions\n(green=boundary; initial=horizontal/radial=wrong direction)',
             fontsize=13)
plt.tight_layout()
out = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', '_diag_circle.png'))
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'\nsaved: {out}')
