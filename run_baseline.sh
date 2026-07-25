#!/bin/bash
# ==============================================================================
# 基线脚本：纯 APGS（无长度/曲率正则、无 GVF、无 merge）
# 只用渲染 loss + width reg + opacity L1 + 层次化 + densify
#
# 用法：bash run_baseline.sh
# ==============================================================================
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PY:-C:/Users/10192/.conda/envs/LIG/python.exe}"
DATA="${DATA_DIR:-D:\Document\StudyAndWorkFile\workspace\test_dataset\EP}"

echo "================================================================"
echo " APGS 基线 | 图目录=$DATA"
echo " 配置: 2048 曲线 + 层次化 + densify + 渲染loss + width reg + opacity L1"
echo " 无: GVF / merge / 长度正则 / 曲率正则 / overlap / 二值化"
echo "================================================================"

PYTHONUTF8=1 "$PY" scripts/main.py \
    --data_dir "$DATA" \
    --exp_name "DanbooRegion" \
    --target_curves 2048 \
    --num_epochs 10000 \
    --lambda_w 5.0 \
    --lr_min 5e-4 \
    --save_init 0 \
    --blur_sigma 1.0 \
    --blur_sigma_end 1.0 \
    --blur_mode bilateral \
    --edge_offset 0.5 \
    --lambda_opbin 0.0 \
    --lambda_length 0.0 \
    --lambda_smooth 0.0 \
    --lambda_overlap 0.0 \
    --lambda_normal 0.0 \
    --lambda_crossing 0.0 \
    --lambda_edge_width 0.0 \
    --lambda_tangent_align 0.0 \
    --snake_w 50.0 \
    --gvf_l0_lambda 0.1 \
    --gvf_guided_densify 0 \
    --adaptive_gvf 0 \
    --redundancy_prune 0 \
    --seed 42 \
    --log_interval 1000

echo ""
echo "================================================================"
echo " 完成。结果在 output/test/"
echo "================================================================"
