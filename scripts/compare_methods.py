"""APGS(本方法) vs Bezier_splatting(BS基线) 对比聚合。
读两边的 metrics_report.csv + 重建图 + SVG，产出：
  - comparison_table.csv  每图 APGS/BS 的 PSNR、SSIM/MS-SSIM、LPIPS、cPSNR 及 Δ
  - <image>_compare.png   5 列并排：原图 | APGS渲染 | APGS-SVG | BS渲染 | BS-SVG
  - psnr_compare.png      每图 PSNR 柱状（APGS vs BS）

注意：两边的图名必须一致 → 用【扁平】的对比图目录（勿嵌套子文件夹，否则 APGS 会加文件夹前缀、BS 不会，名字对不上）。
APGS CSV 列: Image,SSIM,PSNR,LPIPS,cPSNR,cSSIM,sPSNR,sSSIM,OPT(min)
BS   CSV 列: Image,PSNR,MS_SSIM,cPSNR,OPT(s)
"""
import os, io, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["axes.unicode_minus"] = False


def load_csv(d):
    df = pd.read_csv(os.path.join(d, "metrics_report.csv"))
    return df[df["Image"] != "AVERAGE"].copy().set_index("Image")


def svg_to_png(svg_path):
    try:
        from resvg_python import svg_to_png
        return Image.open(io.BytesIO(bytes(svg_to_png(open(svg_path, encoding="utf-8").read())))).convert("RGB")
    except Exception as e:
        print(f"  [warn] resvg {svg_path}: {e}")
        return None


def try_open(path):
    for v in (path, path.replace("\\", "/")):
        if os.path.exists(v):
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apgs_dir", required=True, help="APGS 输出目录（含 metrics_report.csv + *_render.png + *_vector.svg）")
    ap.add_argument("--bs_dir", required=True, help="BS 输出目录（含 metrics_report.csv + *_render.png + *.svg）")
    ap.add_argument("--target_dir", required=True, help="原图目录（扁平，与训练输入同）")
    ap.add_argument("--out", default="output/_compare")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    apgs = load_csv(args.apgs_dir)
    bs = load_csv(args.bs_dir)
    common = sorted(set(apgs.index) & set(bs.index))
    print(f"公共图: {len(common)}  (APGS {len(apgs)}, BS {len(bs)})")
    if not common:
        print("!! 无公共图名。检查两边是否用了同一个【扁平】原图目录。")
        return

    # ---- 指标表 ----
    tbl = pd.DataFrame({"Image": common}).set_index("Image")
    tbl["APGS_PSNR"] = apgs.loc[common, "PSNR"].values
    tbl["BS_PSNR"] = bs.loc[common, "PSNR"].values
    tbl["dPSNR"] = tbl["APGS_PSNR"] - tbl["BS_PSNR"]
    tbl["APGS_SSIM"] = apgs.loc[common, "SSIM"].values if "SSIM" in apgs.columns else np.nan
    tbl["BS_MS_SSIM"] = bs.loc[common, "MS_SSIM"].values if "MS_SSIM" in bs.columns else np.nan
    tbl["APGS_LPIPS"] = apgs.loc[common, "LPIPS"].values if "LPIPS" in apgs.columns else np.nan
    tbl["APGS_cPSNR"] = apgs.loc[common, "cPSNR"].values if "cPSNR" in apgs.columns else np.nan
    tbl["BS_cPSNR"] = bs.loc[common, "cPSNR"].values if "cPSNR" in bs.columns else np.nan
    mean = tbl.mean(numeric_only=True).to_frame().T
    mean["Image"] = "AVERAGE"
    tbl_out = pd.concat([tbl.reset_index(), mean], ignore_index=True)
    tbl_out.to_csv(os.path.join(args.out, "comparison_table.csv"), index=False, float_format="%.4f")

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== 对比表 ===")
    print(tbl_out.to_string(index=False))
    m = tbl.mean(numeric_only=True)
    print(f"\n均值: APGS PSNR={m['APGS_PSNR']:.3f}  BS PSNR={m['BS_PSNR']:.3f}  Δ={m['dPSNR']:+.3f}")
    print(f"      APGS cPSNR={m['APGS_cPSNR']:.3f}  BS cPSNR={m['BS_cPSNR']:.3f}  "
          f"(cPSNR=渲染↔SVG一致性；APGS 高=原语一致)")

    # ---- 每图 5 列并排 ----
    for name in common:
        rows = [("Target", None)]
        # target
        tgt = None
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(args.target_dir, name + ext)
            if os.path.exists(p):
                tgt = Image.open(p).convert("RGB"); break
        rows[0] = ("Target", tgt)
        # APGS render + svg
        apgs_render = try_open(os.path.join(args.apgs_dir, f"{name}_render.png"))
        apgs_render = Image.open(apgs_render).convert("RGB") if apgs_render else None
        # Target 缩放到与 APGS 渲染同尺寸（大图两边都下采样了，原图全分辨率并排会错位）
        if tgt is not None and apgs_render is not None and tgt.size != apgs_render.size:
            tgt = tgt.resize(apgs_render.size, Image.BILINEAR)
        apgs_resvg = os.path.join(args.apgs_dir, f"{name}_svg_resvg.png")
        apgs_svg = Image.open(apgs_resvg).convert("RGB") if os.path.exists(apgs_resvg) \
            else (lambda p: svg_to_png(p))(try_open(os.path.join(args.apgs_dir, f"{name}_vector.svg")))
        # BS render + svg
        bs_render = try_open(os.path.join(args.bs_dir, f"{name}_render.png"))
        bs_render = Image.open(bs_render).convert("RGB") if bs_render else None
        bs_svg = svg_to_png(os.path.join(args.bs_dir, f"{name}.svg"))
        panels = [("Target", tgt), ("APGS render", apgs_render), ("APGS SVG", apgs_svg),
                  ("BS render", bs_render), ("BS SVG", bs_svg)]
        valid = [(t, im) for t, im in panels if im is not None]
        if not valid:
            continue
        h = max(im.height for _, im in valid)
        fig, axes = plt.subplots(1, len(valid), figsize=(3.2 * len(valid), 3.2))
        if len(valid) == 1:
            axes = [axes]
        for ax, (t, im) in zip(axes, valid):
            ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
        a_p = apgs.loc[name, "PSNR"]; b_p = bs.loc[name, "PSNR"]
        fig.suptitle(f"{name}   APGS PSNR={a_p:.2f}  |  BS PSNR={b_p:.2f}", fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"{name}_compare.png"), dpi=140, bbox_inches="tight")
        plt.close()

    # ---- PSNR 柱状 ----
    x = np.arange(len(common)); w = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(common)), 4.5))
    ax.bar(x - w / 2, apgs.loc[common, "PSNR"].values, w, label="APGS (ours)", color="#1f77b4")
    ax.bar(x + w / 2, bs.loc[common, "PSNR"].values, w, label="Bezier_splatting", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(common, rotation=20, ha="right")
    ax.set_ylabel("PSNR (dB)"); ax.set_title("Reconstruction PSNR: APGS vs BS")
    ax.grid(alpha=0.3, axis="y"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "psnr_compare.png"), dpi=160, bbox_inches="tight")
    print(f"\n图/表已存: {args.out}/  (comparison_table.csv, psnr_compare.png, <image>_compare.png)")


if __name__ == "__main__":
    main()
