import os
import time
import torch
import torch.optim as optim
from PIL import Image
import io
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
import argparse
import resvg_python  # 导入你的 resvg_python
import json
import matplotlib.pyplot as plt

# 指标计算相关
import lpips
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_metric
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_metric

# 从其他模块导入
from config import Config as cfg
from dataset import VectorizationDataset
from utils import *
from renderer import CUDABezierRenderer
from model import MultiCurveFitter, prune_by_opacity_threshold, sample_new_curves, apply_resize, make_optimizer, prune_redundant, uniform_init, gvf_init
from snake_prior import SnakePrior
from loss import ImageReconstructionLoss
from tangent_align import tangent_edge_align
from adaptive_gvf import compute_adaptive_gvf_loss

def fit_single_image(target_img, img_name, H, W, lpips_vgg, log_interval=50):
    """
    单张图像优化，并返回 (PSNR, SSIM, LPIPS, OPT_Time_in_mins)
    """
    print(f"\n🚀 开始处理: {img_name} | {W}x{H}")
    start_time = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)  
    
    target_img = target_img.to(cfg.DEVICE)
    target_img_permuted = target_img.permute(1, 2, 0)
    
    save_dir = cfg.OUT_DIR
    os.makedirs(save_dir, exist_ok=True)

    # === 初始化指标记录器 ===
    metrics_history = {
        "iteration": [],
        "psnr": [],
        "ssim": [],
        "loss": [],
        "snake": []
    }

    fitter = MultiCurveFitter(num_curves=cfg.INITIAL_CURVES, w_max=cfg.W_MAX).to(cfg.DEVICE)
    # GVF 力场提前算（init_mode='gvf' 时初始化需要，snake_loss/densify 也复用）
    force_field = SnakePrior.compute_prior_gradient(target_img, kernel_size=25, sigma=8.0,
                                                     l0_lam=args.gvf_l0_lambda)
    if args.init_mode == 'uniform':
        fitter.cp = torch.nn.Parameter(uniform_init(cfg.INITIAL_CURVES, cfg.DEVICE))
    elif args.init_mode == 'gvf':
        fitter.cp = torch.nn.Parameter(gvf_init(cfg.INITIAL_CURVES, force_field, cfg.DEVICE))
    renderer = CUDABezierRenderer(H, W, cfg.DEVICE, steps=cfg.CURVE_STEPS, adaptive=args.adaptive_sampling)
    optimizer = make_optimizer(fitter, lr=cfg.LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.NUM_EPOCHS, eta_min=cfg.LR_MIN)

    # densify 结构引导用的力场：受 --gvf_guided_densify 开关控制（snake_loss 仍用 force_field）
    guidance_field = force_field if args.gvf_guided_densify else None
    # 强化 GVF：distance 模式用边缘距离场（拉力均匀强），force 模式用原力场
    dist_field = SnakePrior.compute_edge_distance(target_img) if args.snake_mode == 'distance' else None
    loss_fn = ImageReconstructionLoss(l1_weight=cfg.L1_WEIGHT, l2_weight=cfg.L2_WEIGHT, ssim_weight=cfg.SSIM_WEIGHT,
                                       blur_sigma=args.blur_sigma, blur_mode=args.blur_mode).to(cfg.DEVICE)
    # ①⑤ 边缘能量图（① 加权 loss + ⑤ 宽度调制 共用）
    edge_energy_4d = None
    if args.edge_weight_alpha > 0 or args.lambda_edge_width > 0:
        with torch.no_grad():
            _g = (0.299*target_img[0] + 0.587*target_img[1] + 0.114*target_img[2]).unsqueeze(0).unsqueeze(0)
            _sx = torch.tensor([[[[-1.,0,1.],[-2.,0,2.],[-1.,0,1.]]]], device=cfg.DEVICE)/8.0
            _sy = torch.tensor([[[[-1.,-2.,-1.],[0,0,0],[1,2,1]]]], device=cfg.DEVICE)/8.0
            _pad = lambda t: torch.nn.functional.pad(t, (1,1,1,1), mode='replicate')
            _ix = torch.nn.functional.conv2d(_pad(_g), _sx)
            _iy = torch.nn.functional.conv2d(_pad(_g), _sy)
            _ee = (_ix**2 + _iy**2).squeeze()
            edge_energy_4d = (_ee / (_ee.max()+1e-8))[None, None].detach()  # (1,1,H,W) 归一化 [0,1]
            if args.edge_weight_alpha > 0:
                loss_fn.edge_weight = (1.0 + args.edge_weight_alpha * _ee / (_ee.max()+1e-8)).detach()

    pbar = tqdm(range(cfg.NUM_EPOCHS + 1), desc=f"Training [{img_name}]", dynamic_ncols=True, leave=False)

    warmup_epochs = int(cfg.NUM_EPOCHS * cfg.WARMUP_FRAC)

    # ② 法向一致性正则：邻近曲线对（每 500 步重算）
    normal_pairs = None
    def _recompute_normal_pairs():
        nonlocal normal_pairs
        with torch.no_grad():
            from scipy.spatial import cKDTree
            centers = fitter.cp.data.mean(dim=1).detach().cpu().numpy()
            k = min(4, len(centers))
            tree = cKDTree(centers)
            _, idx = tree.query(centers, k=k)
            pi = np.repeat(np.arange(len(centers)), k - 1)
            pj = idx[:, 1:].flatten()
            normal_pairs = (torch.tensor(pi, device=cfg.DEVICE), torch.tensor(pj, device=cfg.DEVICE))
    if args.lambda_normal > 0 or args.lambda_crossing > 0:
        _recompute_normal_pairs()

    for epoch in pbar:
        optimizer.zero_grad()
        cp, thickness, color, opacity = fitter.get_params()
        progress = epoch / cfg.NUM_EPOCHS
        
        # GVF 启动时机：--gvf_onset_curves(按曲线数量节点) 或 --gvf_onset(按 epoch)；未到则 0
        if args.gvf_onset_curves is not None:
            current_snake_w = cfg.SNAKE_W if fitter.num_curves >= args.gvf_onset_curves else 0.0
        elif epoch < args.gvf_onset:
            current_snake_w = 0.0
        else:
            since = epoch - args.gvf_onset
            current_snake_w = cfg.SNAKE_W * min(1.0, since / max(1, warmup_epochs))
        
        current_sigma = cfg.SIGMA_START * (cfg.SIGMA_END / cfg.SIGMA_START) ** progress
        # blur 退火：线性衰减，80% 进度时到达 blur_sigma_end（None=不退火）
        if args.blur_sigma_end is not None and args.blur_sigma > 0:
            t = min(1.0, progress / 0.8)  # 0→0.8 线性插值，0.8 后保持终点值
            loss_fn.blur_sigma = args.blur_sigma * (1.0 - t) + max(args.blur_sigma_end, 0.0) * t
        current_tau_op = cfg.TAU_OP_START * (cfg.TAU_OP_END / cfg.TAU_OP_START) ** progress

        rendered, mu_tensor = renderer(cp, thickness, color, opacity, 0.0, current_sigma,
                                        edge_offset=args.edge_offset,
                                        kernel_type=args.kernel_type,
                                        blend_mode=args.blend_mode,
                                        caps=args.endpoint_caps)
        # 保存初始化渲染图（epoch 0，优化前）
        if args.save_init and epoch == 0:
            with torch.no_grad():
                Image.fromarray((rendered.detach().cpu().numpy() * 255).astype(np.uint8)).save(
                    os.path.join(save_dir, f"{img_name}_init.png"))
        render_loss = loss_fn(rendered, target_img_permuted)
        if args.adaptive_gvf:
            snake_loss = compute_adaptive_gvf_loss(mu_tensor, force_field, thickness, mode='exp', k=args.gvf_k)
        else:
            snake_loss = (SnakePrior.compute_loss_distance(mu_tensor, dist_field) if args.snake_mode == 'distance'
                          else SnakePrior.compute_loss(mu_tensor, force_field))
        wr = fitter.width_reg()
        
        # ② 法向一致性正则：邻近曲线的切向应一致
        normal_reg = torch.tensor(0.0, device=cfg.DEVICE)
        if args.lambda_normal > 0 and normal_pairs is not None:
            tan = cp[:, -1] - cp[:, 0]  # (N,2) 端到端方向
            tan = tan / (tan.norm(dim=-1, keepdim=True) + 1e-8)
            pi, pj = normal_pairs
            dots = (tan[pi] * tan[pj]).sum(-1).abs()  # |cos θ|
            normal_reg = (1.0 - dots).mean()

        # ④ 反交叉正则：惩罚邻近+方向垂直的曲线对
        crossing_reg = torch.tensor(0.0, device=cfg.DEVICE)
        if args.lambda_crossing > 0 and normal_pairs is not None:
            pi, pj = normal_pairs
            centers = cp.mean(dim=1)  # (N,2)
            dists = (centers[pi] - centers[pj]).norm(dim=-1)
            prox = torch.exp(-dists**2 / 0.02)  # 近→高
            tan = cp[:, -1] - cp[:, 0]; tan = tan / (tan.norm(dim=-1, keepdim=True) + 1e-8)
            cos = (tan[pi] * tan[pj]).sum(-1).abs()
            crossing_reg = (prox * torch.clamp(0.5 - cos, min=0)).mean()

        # ⑤ 法向宽度调制：惩罚边缘处的粗笔画（边缘→应细）
        edge_width_reg = torch.tensor(0.0, device=cfg.DEVICE)
        if args.lambda_edge_width > 0 and edge_energy_4d is not None:
            cg = cp.mean(dim=1).view(1, -1, 1, 2) * 2.0 - 1.0  # (1,N,1,2) [-1,1]
            ee_at = torch.nn.functional.grid_sample(edge_energy_4d, cg, align_corners=False).squeeze()
            edge_width_reg = (thickness.squeeze() * ee_at).mean()

        # 曲线重叠正则（KD-tree 近邻排斥，防扎堆）
        overlap_reg = fitter.overlap_reg() if args.lambda_overlap > 0 else torch.tensor(0.0, device=cfg.DEVICE)
        # opacity 二值化正则（逼曲线要么覆盖要么消失）
        op_bin_reg = fitter.opacity_bin_reg() if args.lambda_opbin > 0 else torch.tensor(0.0, device=cfg.DEVICE)
        # 长度+曲率正则（防铁丝网伪影）
        len_reg = fitter.length_reg() if args.lambda_length > 0 else torch.tensor(0.0, device=cfg.DEVICE)
        smt_reg = fitter.smoothness_reg() if args.lambda_smooth > 0 else torch.tensor(0.0, device=cfg.DEVICE)

        loss = (render_loss + current_snake_w * snake_loss + cfg.LAMBDA_W * wr
                + cfg.LAMBDA_OPL1 * opacity.mean() + args.lambda_normal * normal_reg
                + args.lambda_crossing * crossing_reg + args.lambda_edge_width * edge_width_reg
                + args.lambda_tangent_align * (tangent_edge_align(cp, force_field) if args.lambda_tangent_align > 0 else 0.0)
                + args.lambda_overlap * overlap_reg + args.lambda_opbin * op_bin_reg
                + args.lambda_length * len_reg + args.lambda_smooth * smt_reg)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(fitter.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        # === 定期记录收敛指标 ===
        if epoch % log_interval == 0:
            with torch.no_grad():
                pred_t = rendered.permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
                tgt_t = target_img.unsqueeze(0).clamp(0, 1)
                cur_psnr = psnr_metric(pred_t, tgt_t, data_range=1.0).item()
                cur_ssim = ssim_metric(pred_t, tgt_t, data_range=1.0).item()
                
                metrics_history["iteration"].append(epoch)
                metrics_history["psnr"].append(float(cur_psnr))
                metrics_history["ssim"].append(float(cur_ssim))
                metrics_history["loss"].append(float(loss.item()))
                metrics_history["snake"].append(float(snake_loss.item()))
                
        if epoch > 0 and epoch % cfg.RELEASE_INTERVAL == 0 and fitter.num_curves < cfg.TARGET_CURVES:
            with torch.no_grad():
                err = (rendered - target_img_permuted).abs().mean(-1)
                to_add = min(cfg.CURVES_PER_RELEASE, cfg.TARGET_CURVES - fitter.num_curves)
                new_cp, nrt, nrc, nro = sample_new_curves(err, target_img_permuted, to_add, cfg.DEVICE, force_field=(guidance_field if (args.gvf_guidance_onset_curves is None or fitter.num_curves >= args.gvf_guidance_onset_curves) else None))
                apply_resize(fitter, torch.ones(fitter.num_curves, dtype=torch.bool, device=cfg.DEVICE), new_cp, nrt, nrc, nro)
                cur_lr = optimizer.param_groups[0]['lr']
                optimizer = make_optimizer(fitter, lr=cur_lr)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.NUM_EPOCHS - epoch), eta_min=cfg.LR_MIN)
                
        elif (cfg.DENSIFY and epoch > 0 and epoch % cfg.DENSIFY_INTERVAL == 0 and epoch < cfg.NUM_EPOCHS - cfg.STOP_BEFORE):
            with torch.no_grad():
                err = (rendered - target_img_permuted).abs().mean(-1)
            keep, n_pruned = prune_by_opacity_threshold(fitter, current_tau_op)
            if n_pruned > 0:
                new_cp, nrt, nrc, nro = sample_new_curves(err, target_img_permuted, n_pruned, cfg.DEVICE, force_field=(guidance_field if (args.gvf_guidance_onset_curves is None or fitter.num_curves >= args.gvf_guidance_onset_curves) else None))
                apply_resize(fitter, keep, new_cp, nrt, nrc, nro)
                cur_lr = optimizer.param_groups[0]['lr']
                optimizer = make_optimizer(fitter, lr=cur_lr)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.NUM_EPOCHS - epoch), eta_min=cfg.LR_MIN)

        # ③+ 法向冗余剪枝 + 补曲线（merge-and-redensify）
        if (args.redundancy_prune and epoch > 0 and epoch % args.merge_interval == 0
                and epoch < cfg.NUM_EPOCHS - cfg.STOP_BEFORE):
            with torch.no_grad():
                err = (rendered - target_img_permuted).abs().mean(-1)
            keep = torch.ones(fitter.num_curves, dtype=torch.bool, device=cfg.DEVICE)
            keep, n_red = prune_redundant(fitter, keep)
            if n_red > 0:
                _g = guidance_field if (args.gvf_guidance_onset_curves is None or fitter.num_curves >= args.gvf_guidance_onset_curves) else None
                new_cp, nrt, nrc, nro = sample_new_curves(err, target_img_permuted, n_red, cfg.DEVICE,
                                                           force_field=_g, thin_min=0.001, thin_max=0.003)
                apply_resize(fitter, keep, new_cp, nrt, nrc, nro)
                cur_lr = optimizer.param_groups[0]['lr']
                optimizer = make_optimizer(fitter, lr=cur_lr)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.NUM_EPOCHS - epoch), eta_min=cfg.LR_MIN)
                print(f"  [merge-redensify ep{epoch}] 剪 {n_red} 冗余 → 补 {n_red} 新曲线 (共 {fitter.num_curves})")

        # ② 每 500 步重算法向一致性邻近对（曲线变了需更新）
        if (args.lambda_normal > 0 or args.lambda_crossing > 0) and epoch > 0 and epoch % 500 == 0:
            _recompute_normal_pairs()

# ================= 导出文件与可视化 =================
    # 保存指标 JSON 文件
    json_path = os.path.join(save_dir, f"{img_name}_metrics_history.json")
    with open(json_path, "w") as f:
        json.dump(metrics_history, f)

    end_time = time.time()
    opt_mins = (end_time - start_time) / 60.0  
    
    with torch.no_grad():
        pred_t = rendered.permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
        tgt_t = target_img.unsqueeze(0).clamp(0, 1)
        val_psnr = psnr_metric(pred_t, tgt_t, data_range=1.0).item()
        val_ssim = ssim_metric(pred_t, tgt_t, data_range=1.0).item()
        
        pred_lpips = pred_t * 2.0 - 1.0
        tgt_lpips = tgt_t * 2.0 - 1.0
        val_lpips = lpips_vgg(pred_lpips, tgt_lpips).item()

    # 获取优化完成的参数并转为 numpy
    final_cp, final_thickness, final_color, final_opacity = [x.detach().cpu().numpy() for x in fitter.get_params()]
    
    # 准备可视化所需的数据格式
    gvf_np = force_field.squeeze().permute(1, 2, 0).detach().cpu().numpy()
    target_img_np = target_img_permuted.detach().cpu().numpy()
    
    # 1. 导出图像边界图 (Ground Truth Edge)
    # save_image_boundary(target_img_np, os.path.join(save_dir, f"{img_name}_boundary.png"))
    
    # 2. 导出梯度热力图 (GVF Magnitude)
    # save_gradient_heatmap(gvf_np, os.path.join(save_dir, f"{img_name}_gvf_heatmap.png"))
    
    # 3. 导出曲线边界覆盖图 (Wireframe over Heatmap)
    # save_curve_boundary_overlay(gvf_np, final_cp, os.path.join(save_dir, f"{img_name}_curve_overlay.png"))
    
    # (保留你原有的散点流线图对比)
    # pts_np = final_cp.reshape(-1, 2) 
    # save_gvf_visualization(gvf_np, pts_np, os.path.join(save_dir, f"{img_name}_gvf_stream.png"))
    
    # 渲染结果与 SVG 导出
    Image.fromarray((rendered.detach().cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(save_dir, f"{img_name}_render.png"))
    
    svg_path = os.path.join(save_dir, f"{img_name}_vector.svg")
    export_standard_svg(svg_path, final_cp, final_thickness, final_color, final_opacity, W, H,
                        linecap=('round' if args.endpoint_caps else 'butt'))

    # === SVG 一致性两组指标（resvg 栅格化 SVG）===
    # cPSNR/cSSIM = CUDA vs SVG     （方案A：渲染器↔矢量直接误差）
    # sPSNR/sSSIM = SVG  vs GT      （方案B：与 PSNR=CUDA vs GT 对照，差距=SVG 相对 CUDA 丢了多少）
    c_psnr = c_ssim = s_psnr = s_ssim = float('nan')
    try:
        svg_content = open(svg_path, encoding='utf-8').read()
        resvg_arr = np.array(Image.open(io.BytesIO(bytes(resvg_python.svg_to_png(svg_content)))).convert('RGB'))
        Image.fromarray(resvg_arr).save(os.path.join(save_dir, f"{img_name}_svg_resvg.png"))
        svg_t = torch.from_numpy(resvg_arr).permute(2, 0, 1).unsqueeze(0).float().div(255.0).clamp(0, 1).to(cfg.DEVICE)
        cuda_t = rendered.detach().permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
        tgt_t = target_img.unsqueeze(0).clamp(0, 1)
        c_psnr = psnr_metric(svg_t, cuda_t, data_range=1.0).item()
        c_ssim = ssim_metric(svg_t, cuda_t, data_range=1.0).item()
        s_psnr = psnr_metric(svg_t, tgt_t, data_range=1.0).item()
        s_ssim = ssim_metric(svg_t, tgt_t, data_range=1.0).item()
    except Exception as e:
        print(f"⚠️ [{img_name}] SVG 一致性指标失败: {e}")

    # === 曲线-边缘对齐度：微元中心到 GT 边缘的平均距离(像素，越低=曲线越贴边) ===
    edge_align = float('nan')
    try:
        import cv2
        g = (0.299 * target_img[0] + 0.587 * target_img[1] + 0.114 * target_img[2]).detach().cpu().numpy()
        gt_edges = cv2.Canny((g * 255).astype(np.uint8), 80, 160)
        gt_dist = cv2.distanceTransform((gt_edges == 0).astype(np.uint8) * 255, cv2.DIST_L2, 3)  # (H,W)
        mu_np = mu_tensor.detach().cpu().numpy()
        xs = np.clip((mu_np[:, 0] * W).astype(int), 0, W - 1)
        ys = np.clip((mu_np[:, 1] * H).astype(int), 0, H - 1)
        edge_align = float(gt_dist[ys, xs].mean())
    except Exception as e:
        print(f"⚠️ [{img_name}] edge_align 失败: {e}")

    return val_psnr, val_ssim, val_lpips, opt_mins, c_psnr, c_ssim, s_psnr, s_ssim, edge_align

def run_experiment():
    print(f"=== 开始实验: {cfg.OUT_DIR} ===")
    dataset = VectorizationDataset(cfg.DATA_DIR, max_res=cfg.MAX_RES)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    # 初始化 LPIPS VGG 模型
    lpips_vgg = lpips.LPIPS(net='vgg').to(cfg.DEVICE)
    
    results = []
    
    for batch_idx, (img_tensor, img_name, H_tensor, W_tensor) in enumerate(dataloader):
        name = img_name[0]
        tensor = img_tensor[0]
        H, W = H_tensor.item(), W_tensor.item()
        try:
            psnr, ssim, lpips_val, opt, c_psnr, c_ssim, s_psnr, s_ssim, edge_align = fit_single_image(tensor, name, H, W, lpips_vgg, log_interval=args.log_interval)
        except Exception as e:
            import traceback
            print(f"⚠️ [{name}] 处理失败，跳过: {e}")
            traceback.print_exc()
            continue

        results.append({
            "Image": name,
            "SSIM": ssim,
            "PSNR": psnr,
            "LPIPS": lpips_val,
            "cPSNR": c_psnr,
            "cSSIM": c_ssim,
            "sPSNR": s_psnr,
            "sSSIM": s_ssim,
            "edge_align": edge_align,   # 曲线微元到 GT 边缘平均距离(px，越低越贴边)
            "OPT(min)": opt
        })
        print(f"[{name}] PSNR: {psnr:.2f} | SSIM: {ssim:.4f} | LPIPS: {lpips_val:.4f} | "
              f"cPSNR: {c_psnr:.2f} | edge_align: {edge_align:.2f}px | Time: {opt:.2f} min")

    # ================= 写入 CSV 与求均值 =================
    df = pd.DataFrame(results)
    mean_row = df.mean(numeric_only=True).to_frame().T
    mean_row['Image'] = 'AVERAGE'
    df = pd.concat([df, mean_row], ignore_index=True)
    
    csv_path = os.path.join(cfg.OUT_DIR, "metrics_report.csv")
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\n🎉 实验完成！统计结果已保存至: {csv_path}")
    print(df.tail(1).to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, default='default_run')
    
    # 基础 Loss 参数 (保留之前的)
    parser.add_argument('--l1_weight', type=float, default=1.0)
    parser.add_argument('--l2_weight', type=float, default=1.0)
    parser.add_argument('--ssim_weight', type=float, default=1.0)
    
    # Group A: 几何先验参数
    parser.add_argument('--snake_w', type=float, default=0.5, help="GVF损失权重")
    parser.add_argument('--edge_weight_alpha', type=float, default=0.0,
                        help="① 边缘加权 loss 强度：w=1+α·edge_energy/max（0=关，建议 1~5）")
    parser.add_argument('--lambda_normal', type=float, default=0.0,
                        help="② 法向一致性正则权重：惩罚邻近曲线方向不一致（0=关，建议 0.01~0.1）")
    parser.add_argument('--lambda_crossing', type=float, default=0.0,
                        help="④ 反交叉正则权重：惩罚邻近+方向垂直的曲线对（0=关）")
    parser.add_argument('--lambda_edge_width', type=float, default=0.0,
                        help="⑤ 法向宽度调制权重：惩罚边缘处的粗笔画（0=关）")
    parser.add_argument('--redundancy_prune', type=int, default=0,
                        help="③+ 法向冗余剪枝+补曲线：周期性合并法向相似+端点近的冗余对，腾出名颍补新曲线（1=开）")
    parser.add_argument('--merge_interval', type=int, default=1000,
                        help="冗余剪枝间隔 epoch（默认 1000）")
    parser.add_argument('--lambda_tangent_align', type=float, default=0.0,
                        help="切向-边缘对齐权重：旋转曲线使切向沿边缘走（0=关，建议 0.1~1.0）")
    parser.add_argument('--adaptive_gvf', type=int, default=0,
                        help="自适应 GVF：细曲线（勾勒）GVF 强、粗曲线（覆盖）GVF 弱（1=开）")
    parser.add_argument('--gvf_k', type=float, default=100.0,
                        help="自适应 GVF exp 衰减率 k：w=exp(-k·thickness)。k 大=更极端（细/粗差距大），k 小=更平缓")
    parser.add_argument('--init_mode', type=str, default='random', choices=['random', 'uniform', 'gvf'],
                        help="曲线初始化：random（随机）/ uniform（均匀网格）/ gvf（GVF 力场峰值+切向定向）")
    parser.add_argument('--lr_min', type=float, default=None,
                        help="cosine LR 衰减下限（默认=config 1e-5。设高如 1e-3 防止后期几乎不学习）")
    parser.add_argument('--lambda_overlap', type=float, default=0.0,
                        help="曲线重叠正则权重：质心距离过近时排斥（0=关，建议 0.1~1.0）")
    parser.add_argument('--lambda_opl1', type=float, default=None,
                        help="opacity L1 权重覆盖（默认=config 0.005。设 0 关闭")
    parser.add_argument('--lambda_opbin', type=float, default=0.0,
                        help="opacity 二值化正则权重：L=mean(o*(1-o))，逼曲线二值化（0=关，建议 1~10）")
    parser.add_argument('--blur_sigma', type=float, default=0.0,
                        help="滤波强度 σ（0=关，建议 1~3）")
    parser.add_argument('--blur_sigma_end', type=float, default=None,
                        help="blur 退火终点（默认 None=不退火，建议 0.0 配合 blur_sigma=2.0 使用）")
    parser.add_argument('--blur_mode', type=str, default='gaussian',
                        choices=['gaussian', 'median', 'bilateral'],
                        help="滤波类型：gaussian(平滑) / median(保边) / bilateral(保边+可微)")
    parser.add_argument('--lambda_length', type=float, default=0.0,
                        help="曲线长度正则权重：拉短拉直曲线，防铁丝网伪影（0=关，建议 0.01~1.0）")
    parser.add_argument('--lambda_smooth', type=float, default=0.0,
                        help="曲率/平滑正则权重：惩罚急弯（0=关，建议 0.01~1.0）")
    parser.add_argument('--lambda_w', type=float, default=10.0, help="宽度正则化权重")
    
    # Group B: 拓扑优化策略
    parser.add_argument('--enable_densify', type=int, default=1, help="1开启自适应剪枝, 0关闭")
    parser.add_argument('--enable_hierarchical', type=int, default=1, help="1开启层次释放(默认), 0关闭")
    parser.add_argument('--initial_curves', type=int, default=None, help="层次释放起始曲线数（默认=config 256）")
    parser.add_argument('--release_interval', type=int, default=None, help="层次释放间隔 epoch（默认=config 500）")
    parser.add_argument('--gvf_onset', type=int, default=0,
                        help="GVF 延迟启动：前 gvf_onset 步 snake_w=0（打底期不开 GVF），之后 ramp 到 SNAKE_W")
    parser.add_argument('--gvf_onset_curves', type=int, default=None,
                        help="GVF 按曲线数量节点启动：num_curves>=该值时开 GVF（与 --gvf_onset 二选一，适配层次化释放节奏）")
    
    # Group C: 曲线数量
    parser.add_argument('--target_curves', type=int, default=1024, help="最终期望的曲线数量")
    parser.add_argument('--log_interval', type=int, default=50, help="记录指标的间隔步数")

    # 运行环境（本机调试用）
    parser.add_argument('--data_dir', type=str, default=None, help="数据集目录（默认 config.DATA_DIR）")
    parser.add_argument('--num_epochs', type=int, default=None, help="训练轮数（默认 config.NUM_EPOCHS）")

    # GVF 结构引导开关：1=densify 新曲线用 GVF 力场沿边缘切向定向；0=纯误差图撒种（关闭 GVF 结构引导）。
    # 与 snake_w 解耦：snake_w 控制 GVF 损失，本开关控制 densify 定向。两者都关才是真正的 w/o GVF。
    parser.add_argument('--gvf_guided_densify', type=int, default=1)
    parser.add_argument('--gvf_guidance_onset_curves', type=int, default=None,
                        help="densify guidance 按曲线数量节点启动：num_curves>=该值时新曲线才沿 GVF 边缘定向（默认 None=始终按 gvf_guided_densify）")
    parser.add_argument('--snake_mode', type=str, default='force', choices=['force', 'distance'],
                        help="GVF loss: force(原版,逐微元F·μ内积,远处弱) / distance(强化版,边缘距离场,拉力均匀强,snake_w 需调小~0.5)")
    parser.add_argument('--gvf_l0_lambda', type=float, default=0.0,
                        help="GVF 前对原图做 L0 梯度最小化平滑，去纹理噪声保留强边缘（0=关，建议 0.01~0.05）")

    # 随机种子：固定 init + densify 随机性，让 with/without 对比只受 GVF 影响（默认 0）。
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save_init', type=int, default=0, choices=[0, 1],
                        help="保存 epoch 0 的初始化渲染图（用于观察初始分布，默认 0=关）")

    # 边缘偏移：将 APG 采样中心从曲线中线移到边界（0=中线, 0.5=边界, 1.0=外侧）
    parser.add_argument('--edge_offset', type=float, default=0.0,
                        help="APG 中心偏移量：0=曲线中线（默认），0.5=贴在边界上")

    # 组件消融 2×2（{核形状} × {合成规则}）
    parser.add_argument('--kernel_type', type=int, default=0, choices=[0, 1],
                        help='核形状：0=VOK 占据核（默认）1=普通各向异性高斯核 σ_v=d/2（BS 风格）')
    parser.add_argument('--blend_mode', type=int, default=0, choices=[0, 1],
                        help='合成规则：0=VDR 原语级双层混合（默认）1=splat 级逐核独立混合（复现自累积）')

    # σ_edge 退火（渲染锐度）：σ_px = σ·W。不传则用 config 默认 0.002→0.0001。
    # 指数退火：σ(t)=start*(end/start)^(t/T)。越小=笔画边越硬。
    parser.add_argument('--sigma_start', type=float, default=None)
    parser.add_argument('--sigma_end', type=float, default=None)

    # K 采样条数消融：每条曲线离散出的 APG 微元段数（默认=config 32）。
    # 只改可微光栅化离散密度，SVG 导出不受影响。见 run_K_ablation.sh
    parser.add_argument('--steps', type=int, default=None,
                        help="每条曲线的 APG 微元段数 K（默认=config 32）")

    # 组件消融第二批（R5-Q4）：自适应采样 / 端点帽
    parser.add_argument('--adaptive_sampling', type=int, default=1, choices=[0, 1],
                        help="1=曲率加权自适应采样（默认）0=均匀采样（消融）")
    parser.add_argument('--endpoint_caps', type=int, default=1, choices=[0, 1],
                        help="1=渲染端帽核+SVG round linecap（默认）0=无端帽+SVG butt linecap（消融）")
    
    args = parser.parse_args()
    
    # 应用基础 Loss 配置
    cfg.L1_WEIGHT = args.l1_weight
    cfg.L2_WEIGHT = args.l2_weight
    cfg.SSIM_WEIGHT = args.ssim_weight
    
    # 应用几何先验配置
    cfg.SNAKE_W = args.snake_w
    cfg.LAMBDA_W = args.lambda_w

    # 运行环境覆盖
    if args.data_dir:
        cfg.DATA_DIR = args.data_dir
    if args.num_epochs:
        cfg.NUM_EPOCHS = args.num_epochs
    if args.sigma_start is not None:
        cfg.SIGMA_START = args.sigma_start
    if args.sigma_end is not None:
        cfg.SIGMA_END = args.sigma_end
    if args.steps is not None:
        assert args.steps >= 1, "steps(K) 必须 >= 1"
        cfg.CURVE_STEPS = args.steps
    if args.lr_min is not None:
        cfg.LR_MIN = args.lr_min
    if args.lambda_opl1 is not None:
        cfg.LAMBDA_OPL1 = args.lambda_opl1
    
    # 应用拓扑策略
    cfg.DENSIFY = bool(args.enable_densify)
    if not bool(args.enable_hierarchical):
        # 如果关闭层次释放，初始曲线直接等于目标曲线，且把释放间隔设为极大值使其不触发
        cfg.INITIAL_CURVES = args.target_curves
        cfg.TARGET_CURVES = args.target_curves
        cfg.RELEASE_INTERVAL = 999999 
    else:
        cfg.TARGET_CURVES = args.target_curves
        if args.initial_curves is not None:
            cfg.INITIAL_CURVES = args.initial_curves       # 渐进增长起点
        if args.release_interval is not None:
            cfg.RELEASE_INTERVAL = args.release_interval   # 释放间隔
        print(f"[hierarchical] INITIAL={cfg.INITIAL_CURVES} → TARGET={cfg.TARGET_CURVES}, "
              f"RELEASE_INTERVAL={cfg.RELEASE_INTERVAL}, CURVES_PER_RELEASE={cfg.CURVES_PER_RELEASE}")
    
    # 创建输出目录
    cfg.OUT_DIR = os.path.join("output", args.exp_name)
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    
    run_experiment()