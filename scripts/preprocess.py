"""图像预处理：将复杂自然图简化为更适合矢量化的"线条化"版本。
1. 双边滤波：平滑纹理噪声、保留边缘
2. 可选后色调分离：减少颜色数，使色块更干净

用法：
  python scripts/preprocess.py --input 图.png --output 图_pre.png
  python scripts/preprocess.py --input_dir 目录/ --output_dir 目录_pre/
可选参数：
  --bilateral_d 9      滤波邻域直径（越大越平滑）
  --bilateral_sigma 75 颜色/空间 sigma（越大保留边缘越强）
  --posterize 0        颜色调色板大小（0=不做，16/32=常见）
  --edge_enhance 0     边缘增强强度（0=不做）
"""
import os, argparse, glob
import numpy as np
import cv2
from PIL import Image

def preprocess(img_np, bi_d=9, bi_sigma=75, posterize=0, edge_enhance=0):
    """img_np: (H,W,3) float32 [0,1]"""
    # 1. 双边滤波：平滑纹理、保留边缘
    img_u8 = (img_np * 255).astype(np.uint8)
    smoothed = cv2.bilateralFilter(img_u8, bi_d, bi_sigma, bi_sigma)

    # 2. 可选：边缘增强（拉普拉斯锐化）
    if edge_enhance > 0:
        gray = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY)
        edges = cv2.Laplacian(gray, cv2.CV_64F)
        edges = np.clip(edges * edge_enhance, -255, 255)
        edge_map = np.abs(edges).astype(np.float32) / 255.0
        # 在边缘处增强对比度
        smoothed = smoothed.astype(np.float32)
        for c in range(3):
            smoothed[:,:,c] = smoothed[:,:,c] * (1 - edge_map * 0.3) + \
                              (smoothed[:,:,c] > 128).astype(np.float32) * 255 * edge_map * 0.3
        smoothed = np.clip(smoothed, 0, 255).astype(np.uint8)

    # 3. 可选：后色调分离（减少颜色数）
    if posterize > 0:
        # 量化到 K 个色阶
        step = 255 // (posterize - 1)
        smoothed = (smoothed // step * step).clip(0, 255)

    return smoothed.astype(np.float32) / 255.0

def main():
    ap = argparse.ArgumentParser(description='图像预处理器：简化为矢量友好版本')
    ap.add_argument('--input', type=str, help='单张图像路径')
    ap.add_argument('--input_dir', type=str, help='批量处理目录')
    ap.add_argument('--output', type=str, help='单张输出路径')
    ap.add_argument('--output_dir', type=str, help='批量输出目录')
    ap.add_argument('--bilateral_d', type=int, default=9)
    ap.add_argument('--bilateral_sigma', type=float, default=75)
    ap.add_argument('--posterize', type=int, default=0, help='颜色数（0=不做）')
    ap.add_argument('--edge_enhance', type=float, default=0, help='边缘增强（0=不做）')
    args = ap.parse_args()

    if args.input:
        # 单张
        img = np.array(Image.open(args.input).convert('RGB')) / 255.0
        out = preprocess(img, args.bilateral_d, args.bilateral_sigma, args.posterize, args.edge_enhance)
        out_path = args.output or args.input.replace('.', '_pre.')
        Image.fromarray((out * 255).astype(np.uint8)).save(out_path)
        print(f'saved: {out_path}')
    elif args.input_dir:
        # 批量
        out_dir = args.output_dir or args.input_dir.rstrip('/') + '_pre'
        os.makedirs(out_dir, exist_ok=True)
        for f in sorted(os.listdir(args.input_dir)):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img = np.array(Image.open(os.path.join(args.input_dir, f)).convert('RGB')) / 255.0
            out = preprocess(img, args.bilateral_d, args.bilateral_sigma, args.posterize, args.edge_enhance)
            Image.fromarray((out * 255).astype(np.uint8)).save(os.path.join(out_dir, f))
            print(f'  {f} -> {out_dir}/{f}')
    else:
        ap.error('需要 --input 或 --input_dir')

if __name__ == '__main__':
    main()
