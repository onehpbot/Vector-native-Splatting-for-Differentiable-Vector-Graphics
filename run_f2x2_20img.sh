#!/bin/bash
# 2×2 组件消融:20 图 × 2048 曲线 × 10000 iters,4 臂并行 + 收敛轮次分析
cd /data/workspace_PH/APGS-for-Differentiable-Vectorization
PY=~/miniconda3/envs/torch291/bin/python
DATA=/data/workspace_PH/dataset/DIV2K_first20
COMMON="--data_dir $DATA --num_epochs 10000 --target_curves 2048 --log_interval 100 --seed 42 --l1_weight 1.0 --l2_weight 1.0 --ssim_weight 1.0 --lambda_w 10.0 --snake_w 0 --gvf_guided_densify 0"
PIDS=""
for spec in "gauss_splat 1 1" "gauss_vdr 1 0" "vok_splat 0 1" "vok_vdr 0 0"; do
  set -- $spec
  NAME=f2x2_$1; KT=$2; BM=$3
  echo "[$(date '+%H:%M:%S')] launch $NAME (kt=$KT bm=$BM)"
  PYTHONUTF8=1 $PY scripts/main.py --exp_name "$NAME" $COMMON --kernel_type $KT --blend_mode $BM > logs_f2x2/$NAME.log 2>&1 &
  PIDS="$PIDS $!"
done
FAIL=0
for p in $PIDS; do wait $p || FAIL=1; done
echo "[$(date '+%H:%M:%S')] all done FAIL=$FAIL"
if [ $FAIL -eq 0 ]; then
  PYTHONUTF8=1 $PY scripts/aggregate_ablation.py \
    --cond g11=output/f2x2_gauss_splat --cond g10=output/f2x2_gauss_vdr \
    --cond v01=output/f2x2_vok_splat --cond v00=output/f2x2_vok_vdr \
    --ref v00 --out output/_f2x2_ablation > logs_f2x2/aggregate.log 2>&1 \
    && echo "aggregate OK" || echo "aggregate FAILED"
  # 收敛轮次分析:PSNR 首次稳定达到终值 99% 之后不再低于该阈值 = 收敛
  PYTHONUTF8=1 $PY - <<'PYEOF' > logs_f2x2/convergence.txt 2>&1
import json, glob, os
import numpy as np
print("收敛轮次判定: 最后一次 PSNR < 99%·终值 的下一个记录点(即此后不再跌破阈值)")
print(f"{'arm':<18}{'n_img':>6}{'conv_iter_mean':>16}{'conv_iter_med':>15}{'final_PSNR':>12}")
for arm in ["gauss_splat","gauss_vdr","vok_splat","vok_vdr"]:
    its = []
    fins = []
    for f in glob.glob(f"output/f2x2_{arm}/*_metrics_history.json"):
        d = json.load(open(f))
        psnr = np.asarray(d["psnr"], float); it = np.asarray(d["iteration"], float)
        thr = 0.99 * psnr[-1]
        below = np.where(psnr < thr)[0]
        conv = it[below[-1] + 1] if len(below) else it[0]
        its.append(conv); fins.append(psnr[-1])
    print(f"{arm:<18}{len(its):>6}{np.mean(its):>16.0f}{np.median(its):>15.0f}{np.mean(fins):>12.3f}")
PYEOF
  cat logs_f2x2/convergence.txt
fi
echo "F2X2 ALL DONE $(date '+%F %T')"
