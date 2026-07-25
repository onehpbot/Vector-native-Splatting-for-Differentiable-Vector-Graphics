"""③ 笔画合并（后处理）：把端点邻近 + 方向相似的曲线合并为更长笔画，减少 SVG 笔画数。
用法：python scripts/merge_curves.py --input output/ew_0/01_vector.svg --output merged.svg
"""
import re, argparse, os
import numpy as np
from scipy.spatial import cKDTree

def parse_svg_paths(svg_text):
    """解析 SVG → list of dict(d, start, end, tangent, stroke, width, opacity)。"""
    paths = []
    for m in re.finditer(
        r'<path d="([^"]+)"[^>]*stroke="rgb\(([^)]*)\)"[^>]*stroke-width="([^"]*)"[^>]*stroke-opacity="([^"]*)"',
        svg_text):
        d = m.group(1)
        nums = re.findall(r'[\-\d.]+', d)
        vals = list(map(float, nums))
        start = np.array(vals[0:2])
        end = np.array(vals[-2:])
        tan = end - start
        norm = np.linalg.norm(tan)
        tangent = tan / norm if norm > 1e-8 else np.array([1.0, 0.0])
        r, g, b = map(float, m.group(2).split(','))
        paths.append(dict(d=d, start=start, end=end, tangent=tangent,
                          rgb=(r, g, b), width=float(m.group(3)), opacity=float(m.group(4))))
    return paths

def merge_paths(paths, dist_thresh=5.0, cos_thresh=0.8):
    """贪心合并：end_i ≈ start_j 且方向一致 → 连。返回合并后的 path 列表。"""
    n = len(paths)
    starts = np.array([p['start'] for p in paths])
    tree = cKDTree(starts)
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)

    for i in range(n):
        ei = paths[i]['end']
        neighbors = tree.query_ball_point(ei, dist_thresh)
        for j in neighbors:
            if j == i or find(i) == find(j): continue
            cos = abs(np.dot(paths[i]['tangent'], paths[j]['tangent']))
            if cos > cos_thresh:
                union(i, j)

    # 按组拼接 d-string
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(paths[members[0]])
            continue
        # 按 start→end 链排序（贪心：找最连通的顺序）
        members_paths = [paths[m] for m in members]
        p0 = members_paths[0]
        d_combined = p0['d']
        for p in members_paths[1:]:
            # 去掉 p 的 M 前缀，拼到 d_combined 后
            d_p = re.sub(r'^M [\-\d.]+ [\-\d.]+ ', '', p['d'])
            d_combined += ' ' + d_p
        merged.append(dict(d=d_combined, start=p0['start'], end=members_paths[-1]['end'],
                           tangent=p0['tangent'], rgb=p0['rgb'], width=p0['width'], opacity=p0['opacity']))
    return merged

def write_svg(merged, W, H, out_path):
    lines = [f'<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
             f'  <rect width="{W}" height="{H}" fill="white" />']
    for p in merged:
        r, g, b = p['rgb']
        lines.append(f'  <path d="{p["d"]}" stroke="rgb({int(r)},{int(g)},{int(b)})" '
                     f'stroke-width="{p["width"]:.2f}" stroke-opacity="{p["opacity"]:.3f}" '
                     f'fill="none" stroke-linecap="round" stroke-linejoin="round" />')
    lines.append('</svg>')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--dist', type=float, default=5.0, help='端点距离阈值(px)')
    ap.add_argument('--cos', type=float, default=0.8, help='方向余弦阈值(>此值=方向一致)')
    args = ap.parse_args()

    text = open(args.input, encoding='utf-8').read()
    W = int(re.search(r'width="(\d+)"', text).group(1))
    H = int(re.search(r'height="(\d+)"', text).group(1))
    paths = parse_svg_paths(text)
    print(f"原始笔画数: {len(paths)}")
    merged = merge_paths(paths, args.dist, args.cos)
    print(f"合并后笔画数: {len(merged)}  (减少 {len(paths)-len(merged)} = {(1-len(merged)/len(paths))*100:.1f}%)")
    write_svg(merged, W, H, args.output)
    print(f"已保存: {args.output}")
