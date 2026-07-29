# Vector-native-Splatting-for-Differentiable-Vector-Graphics

**Differentiable 2D vector stroke rendering for image vectorization.**

Given a raster image → optimizes a set of cubic Bézier strokes (color, thickness, opacity) with a custom CUDA differentiable renderer → exports a clean, single-color-per-curve SVG.

---

## Quick Start
### Cloning the Repository

```bash
# https
git clone https://github.com/onehpbot/Vector-native-Splatting-for-Differentiable-Vector-Graphics.git

# After cloning the repository, please also clone the 2D Gaussian rasterization from:
cd Vector-native-Splatting-for-Differentiable-Vector-Graphics

git clone https://github.com/onehpbot/gsplat.git

cd gsplat
pip install .[dev]

```
### Train
```bash
# Full pipeline with GVF edge guidance
python scripts/main.py \
    --data_dir /path/to/images \
    --exp_name my_experiment \
    --target_curves 2048 \
    --snake_w 50 \
    --gvf_guided_densify 1 \
    --seed 42
```

**Requirements:** Python 3.10, PyTorch 2.5+, CUDA 12.1, gsplat (modified), kornia, scipy, Pillow.
