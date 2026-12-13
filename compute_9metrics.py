# -*- coding: utf-8 -*-
"""9 指标全表计算:VS/BS/DiffVG × 256/512/1024 × 20 图(0801-0820)。
指标:SSIM/PSNR/LPIPS(render vs GT) + cPSNR/cSSIM/cLPIPS(render↔SVG) + sPSNR/sSSIM/sLPIPS(SVG vs GT)
"""
import io, os, sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
import lpips as lpips_mod
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_m
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_m
import resvg_python

GT_DIR = "/data/workspace_PH/diffvg_server/gt_800"
NAMES = [f"08{i:02d}" for i in range(1, 21)]

SOURCES = {
    "Ours": {  # VS 代码预算 = 论文预算 × 2(参数对齐)
        "256": "/data/workspace_PH/APGS-for-Differentiable-Vectorization/output/DIV2K_valid_HR-512",
        "512": "/data/workspace_PH/APGS-for-Differentiable-Vectorization/output/DIV2K_valid_HR-1024",
        "1024": "/data/workspace_PH/APGS-for-Differentiable-Vectorization/output/DIV2K_valid_HR-2048",
    },
    "BS": {
        "256": "/data/workspace_PH/BS_Bezier_splatting/output_bs20u15_256",
        "512": "/data/workspace_PH/BS_Bezier_splatting/output_bs20u15_512",
        "1024": "/data/workspace_PH/BS_Bezier_splatting/output_bs20u15_1024",
    },
    "DiffVG": {
        "256": "/data/workspace_PH/diffvg_server/output_diffvg_7m_256",
        "512": "/data/workspace_PH/diffvg_server/output_diffvg_7m_512",
        "1024": "/data/workspace_PH/diffvg_server/output_diffvg_7m_1024",
    },
}


def load_img(path):
    return torch.from_numpy(np.array(Image.open(path).convert("RGB")).astype(np.float32)
                            / 255.0).permute(2, 0, 1).unsqueeze(0)


def resvg_img(svg_path):
    svg = open(svg_path, encoding="utf-8").read()
    arr = np.array(Image.open(io.BytesIO(bytes(resvg_python.svg_to_png(svg)))).convert("RGB"))
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_vgg = lpips_mod.LPIPS(net="vgg").to(device)

    rows = []
    for method, budgets in SOURCES.items():
        for budget, base in budgets.items():
            for name in NAMES:
                render_p = os.path.join(base, f"{name}_render.png")
                svg_resvg_p = os.path.join(base, f"{name}_svg_resvg.png")
                svg_raw_p = os.path.join(base, f"{name}_vector.svg")
                bs_svg_p = os.path.join(base, f"{name}.svg")
                gt_p = os.path.join(GT_DIR, f"{name}.png")

                if not os.path.exists(render_p) or not os.path.exists(gt_p):
                    print(f"  skip {method}/{budget}/{name}: missing files")
                    continue

                render = load_img(render_p).to(device)
                gt = load_img(gt_p).to(device)

                # SVG 栅格化: 优先用已有的 resvg PNG,否则现场栅格化
                if os.path.exists(svg_resvg_p):
                    svg = load_img(svg_resvg_p).to(device)
                elif os.path.exists(svg_raw_p):
                    svg = resvg_img(svg_raw_p).to(device)
                elif os.path.exists(bs_svg_p):
                    svg = resvg_img(bs_svg_p).to(device)
                else:
                    print(f"  skip {method}/{budget}/{name}: no SVG")
                    continue

                # 尺寸对齐
                if svg.shape != render.shape:
                    svg = torch.nn.functional.interpolate(
                        svg, size=render.shape[2:], mode="bilinear", align_corners=False)
                if gt.shape != render.shape:
                    gt = torch.nn.functional.interpolate(
                        gt, size=render.shape[2:], mode="bilinear", align_corners=False)

                lp = lambda a, b: lpips_vgg((a * 2 - 1).clamp(-1, 1), (b * 2 - 1).clamp(-1, 1)).item()

                row = {
                    "Method": method, "Budget": budget, "Image": name,
                    "SSIM": ssim_m(render, gt, data_range=1.0).item(),
                    "PSNR": psnr_m(render, gt, data_range=1.0).item(),
                    "LPIPS": lp(render, gt),
                    "cPSNR": psnr_m(svg, render, data_range=1.0).item(),
                    "cSSIM": ssim_m(svg, render, data_range=1.0).item(),
                    "cLPIPS": lp(svg, render),
                    "sPSNR": psnr_m(svg, gt, data_range=1.0).item(),
                    "sSSIM": ssim_m(svg, gt, data_range=1.0).item(),
                    "sLPIPS": lp(svg, gt),
                }
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv("nine_metrics_full.csv", index=False, float_format="%.4f")

    # 汇总表
    metrics = ["SSIM", "PSNR", "LPIPS", "cPSNR", "cSSIM", "cLPIPS", "sPSNR", "sSSIM", "sLPIPS"]
    print("\n" + "=" * 110)
    print(f"{'Method':>8} {'Budget':>7} ", end="")
    for m in metrics:
        print(f"{m:>9}", end="")
    print()
    print("-" * 110)
    for method in ["Ours", "BS", "DiffVG"]:
        for budget in ["256", "512", "1024"]:
            sub = df[(df["Method"] == method) & (df["Budget"] == budget)]
            if len(sub) == 0:
                continue
            print(f"{method:>8} {budget:>7} ", end="")
            for m in metrics:
                print(f"{sub[m].mean():>9.3f}", end="")
            print(f"  (n={len(sub)})")
    print("=" * 110)


if __name__ == "__main__":
    main()
