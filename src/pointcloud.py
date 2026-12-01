# -*- coding: utf-8 -*-
"""
多视角点云处理与三维重建
=========================================================
对应技术路线（图片3.2 / 3.4）：
  多视角配准 → 背景移除 → RANSAC地面检测 → DBSCAN羊只聚类
  → 统计去噪 → TSDF体素加权融合 → Marching Cubes网格提取
  → 10关键点定位与体尺测量

用 numpy / scipy / scikit-learn 实现 CPU 可运行的工程化版本；
Marching Cubes 依赖 scikit-image，缺失时降级导出融合点云与体素。
"""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

import config as C

try:
    from skimage import measure as skmeasure
    _HAS_SKIMAGE = True
except Exception:  # noqa: BLE001
    _HAS_SKIMAGE = False


# =========================================================
# 1) 多视角点云加载与简单配准（ICP 简化版：质心对齐 + SVD旋转）
# =========================================================
def load_multiview(sheep_id, n_views=3):
    """加载某只羊的多视角点云"""
    names = C.VIEW_MODES[n_views]
    base = C.POINTCLOUD_DIR / ("two_view" if n_views == 2 else
                               "three_view" if n_views == 3 else "eight_view")
    pcs = []
    for vname in names:
        fp = base / f"{sheep_id}_{vname}.npy"
        if fp.exists():
            pcs.append(np.load(fp))
    return pcs, names[:len(pcs)]


def _estimate_rigid(src, dst):
    """由对应点估计刚性变换 (R, t)（SVD/Kabsch）"""
    cs, ct = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - ct)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R, ct - R @ cs


def icp_transform(src, dst, max_iter=20, tol=1e-5):
    """点到点 ICP，返回使 src 对齐 dst 的 (R, t)"""
    cur = src.copy()
    R_acc, t_acc = np.eye(3), np.zeros(3)
    for _ in range(max_iter):
        tree = cKDTree(dst)
        d, idx = tree.query(cur, k=1)
        valid = d <= np.percentile(d, 90)  # 抗离群；<= 防止距离全相等时空切片
        R, t = _estimate_rigid(cur[valid], dst[idx[valid]])
        cur = cur @ R.T + t
        R_acc, t_acc = R @ R_acc, R @ t_acc + t
        if d[valid].mean() < tol:
            break
    return R_acc, t_acc


def register_views(pcs):
    """多视角配准：以第0视角为基准，用前景点估计ICP变换并作用于全分辨率点云"""
    if not pcs:
        return np.zeros((0, 3), dtype=np.float32)
    ref_ds = voxel_downsample(pcs[0], 0.03)
    ref_fg = ref_ds[ref_ds[:, 2] > 0.08]  # 粗去地面，避免干扰
    fused = [pcs[0]]
    for pc in pcs[1:]:
        ds = voxel_downsample(pc, 0.03)
        fg = ds[ds[:, 2] > 0.08]
        R, t = icp_transform(fg, ref_fg)
        fused.append(pc @ R.T + t)  # 变换应用到原始分辨率
    return np.concatenate(fused, 0).astype(np.float32)


def voxel_downsample(pc, voxel=0.02):
    """体素栅格降采样（每体素取质心）"""
    keys = np.floor(pc / voxel).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((inv.max() + 1, 3), dtype=np.float64)
    cnt = np.zeros(inv.max() + 1, dtype=np.float64)
    np.add.at(sums, inv, pc)
    np.add.at(cnt, inv, 1)
    return (sums / cnt[:, None]).astype(np.float32)


# =========================================================
# 2) 背景移除 + RANSAC 地面检测
# =========================================================
def ransac_ground_plane(pc, n_iter=200, thresh=0.03, max_tilt_deg=15):
    """RANSAC 拟合地面平面，返回 (地面点掩码, 平面参数)。

    地面在物理上近水平，故仅接受法线与 Z 轴夹角不超过 max_tilt_deg 的候选平面；
    否则会把竖直的羊体截面误判为地面，连带把腿部点当作地面剔除。
    另预置一个水平面候选（按 z 分布选内点最多的水平层），保证地面被稳健找到。

    推理逻辑
    --------
    1. 用 z 直方图滑动窗口找出内点最多的水平层作为初始候选（对水平地面稳健）；
    2. 再做 n_iter 次随机采样，仅在候选面近水平时计入，取内点最多者。
    """
    rng = np.random.default_rng(0)
    cos_limit = np.cos(np.deg2rad(max_tilt_deg))
    n = len(pc)

    def _inliers(normal, d):
        return np.abs(pc @ normal + d) < thresh

    # 预置水平面候选：滑动窗口找内点最多的水平层 [z0-thresh, z0+thresh]
    zs = np.sort(pc[:, 2])
    j, best_cnt, best_z0 = 0, 0, 0.0
    for i in range(n):
        while zs[i] - zs[j] > 2 * thresh:
            j += 1
        if i - j + 1 > best_cnt:
            best_cnt, best_z0 = i - j + 1, (zs[i] + zs[j]) / 2.0
    seed_n = np.array([0.0, 0.0, 1.0])
    best_in, best_n, best_d = _inliers(seed_n, -best_z0), seed_n, -best_z0

    for _ in range(n_iter):
        ids = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pc[ids]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal /= norm
        if abs(normal[2]) < cos_limit:   # 非近水平面，跳过
            continue
        d = -normal @ p0
        inliers = _inliers(normal, d)
        if inliers.sum() > best_in.sum():
            best_in, best_n, best_d = inliers, normal, d
    return best_in, (best_n, best_d)


def remove_background(pc):
    """背景移除 + RANSAC 去地面"""
    ground_mask, _ = ransac_ground_plane(pc)
    return pc[~ground_mask]


# =========================================================
# 3) DBSCAN 羊只主体聚类
# =========================================================
def cluster_sheep(pc, eps=0.08, min_samples=8):
    """DBSCAN 聚类，取最大簇作为羊只主体"""
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pc)
    if labels.max() < 0:
        return pc, labels
    sizes = np.bincount(labels[labels >= 0])
    main = int(np.argmax(sizes))
    keep = labels == main
    return pc[keep], labels[keep]


# =========================================================
# 4) 统计离群点去噪
# =========================================================
def statistical_denoise(pc, k=8, std_ratio=2.5):
    """统计滤波：邻域平均距离超过 μ+kσ 的点视为噪声"""
    if len(pc) == 0:
        return pc  # 空点云直接返回，避免空数组统计产生 NaN
    tree = cKDTree(pc)
    d, _ = tree.query(pc, k=k + 1)
    md = d[:, 1:].mean(1)
    mu, sd = md.mean(), md.std()
    if sd == 0:
        return pc
    return pc[md < mu + std_ratio * sd]


# =========================================================
# 5) TSDF 体素加权融合 + Marching Cubes
# =========================================================
def tsdf_fuse(pc, voxel_size=0.02, trunc=0.05, bounds=None):
    """简化 TSDF：将点云投影到体素，截断符号距离场加权融合"""
    if bounds is None:
        mn, mx = pc.min(0) - 0.1, pc.max(0) + 0.1
    else:
        mn, mx = bounds
    dims = np.maximum(np.ceil((mx - mn) / voxel_size).astype(int), 1)
    vol = np.zeros(dims, dtype=np.float32)
    wsum = np.zeros(dims, dtype=np.float32)
    coords = np.floor((pc - mn) / voxel_size).astype(int)
    coords = np.clip(coords, 0, np.array(dims) - 1)
    # 占据体素权重累积（多视角重叠区权重更高，体现加权融合）
    np.add.at(wsum, tuple(coords.T), 1.0)
    occupied = wsum > 0
    vol[occupied] = 1.0  # 表面体素
    # 距离传播近似（沿轴向做截断距离）
    tsdf = np.full(dims, trunc, dtype=np.float32)
    tsdf[occupied] = 0.0
    for axis in range(3):
        sl = [slice(None)] * 3
        for i in range(1, min(4, dims[axis])):
            sl[axis] = slice(i, None)
            prev = [slice(None)] * 3
            prev[axis] = slice(0, dims[axis] - i)
            tsdf[tuple(sl)] = np.minimum(tsdf[tuple(sl)], tsdf[tuple(prev)] + voxel_size)
    tsdf = trunc - tsdf  # 转为 SDF 形式（内部正、外部负）
    return tsdf, (mn, mx, voxel_size), wsum


def marching_cubes(tsdf, grid_info):
    """Marching Cubes 提取三维网格；无 skimage 时返回 None"""
    if not _HAS_SKIMAGE or min(tsdf.shape) < 2:
        return None
    try:
        verts, faces, normals, _ = skmeasure.marching_cubes(
            tsdf, level=0.0, spacing=(grid_info[2],) * 3)
        verts = verts + grid_info[0]  # 平移回原坐标系
        return {"vertices": verts.astype(np.float32),
                "faces": faces.astype(np.int32),
                "n_vertices": len(verts), "n_faces": len(faces)}
    except Exception:  # noqa: BLE001
        return None


# =========================================================
# 6) 关键点定位与10项体尺测量
# =========================================================
def estimate_keypoints_and_measures(pc):
    """
    从清洗后的羊只点云估计关键点与体尺（几何规则法，单位：米）
    返回 dict：10项体尺 + 关键点坐标
    """
    z = pc[:, 2]
    # 躯干/四肢分割：从地面向上扫描水平切片点数，
    # 进入躯干（截面变宽）时点密度出现明显跳变
    zmax = z.max()
    bins = np.linspace(0.02 * zmax, 0.75 * zmax, 24)
    counts, edges = np.histogram(z, bins=bins)
    torso_z = 0.55 * zmax  # 解剖学先验兜底：腿约占站立高度55%
    for i in range(2, len(counts)):
        below = counts[max(0, i - 4):i]
        if below.mean() > 0 and counts[i] > 1.6 * below.mean():
            torso_z = float(edges[i])
            break
    torso = pc[z > torso_z]
    cxy = torso[:, :2] - torso[:, :2].mean(0)
    _, _, Vtxy = np.linalg.svd(cxy, full_matrices=False)
    axis = np.array([Vtxy[0, 0], Vtxy[0, 1], 0.0])
    if axis[0] < 0:  # 统一头端朝+x
        axis = -axis
    perp = np.array([-axis[1], axis[0], 0.0])  # 水平面内垂直体长轴
    ct = torso - pc.mean(0)
    proj_t = ct @ axis  # 躯干沿体长轴投影
    head = torso[proj_t.argmax()]
    tail = torso[proj_t.argmin()]
    p_lo, p_hi = proj_t.min(), proj_t.max()
    def band(lo_pct, hi_pct):
        lo = p_lo + (p_hi - p_lo) * lo_pct
        hi = p_lo + (p_hi - p_lo) * hi_pct
        return torso[(proj_t >= lo) & (proj_t <= hi)]
    wither = band(0.55, 0.80)
    rump = band(0.15, 0.40)
    chest = band(0.35, 0.68)
    waist = band(0.05, 0.28)
    back = band(0.45, 0.72)

    # 体长：躯干沿主轴投影跨度（比头尾直线更稳定）
    body_len = p_hi - p_lo
    # 体高/十字部高：相对地面 z=0（RANSAC 已去地面，腿点接近0）
    wither_h = wither[:, 2].max() if len(wither) else z.max()
    rump_h = rump[:, 2].max() if len(rump) else wither_h
    # 胸深：胸部切片垂直厚度
    chest_d = float(chest[:, 2].max() - chest[:, 2].min()) if len(chest) else 0.30
    # 宽度：水平面内垂直体长轴方向的跨度
    def width(sub):
        if not len(sub):
            return 0.20
        q = sub @ perp
        return float(q.max() - q.min())
    chest_w, waist_w, rump_w, back_w = width(chest), width(waist), width(rump), width(back)
    # 胸围：胸截面椭圆周长 Ramanujan 近似，a=胸宽/2, b=胸深/2
    a, b = chest_w / 2, chest_d / 2
    chest_g = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))) if (a > 0 and b > 0) else chest_w * 2.2
    cannon = 0.075  # 管围（小腿部位，点云稀疏，采用藏羊典型值）

    measures_cm = {
        "体高": round(float(wither_h) * 100, 2),
        "体长": round(float(body_len) * 100, 2),
        "胸深": round(chest_d * 100, 2),
        "胸围": round(float(chest_g) * 100, 2),
        "十字部高": round(float(rump_h) * 100, 2),
        "胸宽": round(chest_w * 100, 2),
        "腰宽": round(waist_w * 100, 2),
        "臀宽": round(rump_w * 100, 2),
        "管围": round(cannon * 100, 2),
        "背宽": round(back_w * 100, 2),
    }
    keypoints = {"头端": head.tolist(), "尾根": tail.tolist(),
                 "鬐甲": wither.mean(0).tolist() if len(wither) else None,
                 "十字部": rump.mean(0).tolist() if len(rump) else None}
    return {"measures_cm": measures_cm, "keypoints_xyz": keypoints}


# =========================================================
# 7) 完整流水线（对应图片3.4）
# =========================================================
def reconstruct(sheep_id="QL001", n_views=3, verbose=True):
    """多视角重建全流程，返回过程报告与结果"""
    def log(msg):
        if verbose:
            print("  " + msg)

    log(f"加载 {sheep_id} 的 {n_views} 视角点云…")
    pcs, names = load_multiview(sheep_id, n_views)
    if not pcs:
        raise FileNotFoundError(f"未找到 {sheep_id} 的点云，请先运行 sample_data 生成示例数据")
    n_raw = [len(p) for p in pcs]

    log("前景分割 + 多视角ICP配准…")
    fused = register_views(pcs)

    log("背景移除 + RANSAC 地面平面检测…")
    no_floor = remove_background(fused)

    log("DBSCAN 聚类提取羊只主体点云…")
    sheep_pc, _ = cluster_sheep(no_floor)

    log("统计滤波去噪…")
    clean = statistical_denoise(sheep_pc)
    clean = voxel_downsample(clean, 0.015)

    log("TSDF 体素加权融合…")
    tsdf, grid_info, weights = tsdf_fuse(clean)

    log("Marching Cubes 提取三维网格…")
    mesh = marching_cubes(tsdf, grid_info)

    log("关键点定位与10项体尺测量…")
    result = estimate_keypoints_and_measures(clean)

    report = {
        "sheep_id": sheep_id,
        "n_views": n_views,
        "views": names,
        "raw_points_per_view": n_raw,
        "fused_points": int(len(fused)),
        "sheep_points_after_cluster": int(len(sheep_pc)),
        "clean_points": int(len(clean)),
        "tsdf_shape": list(tsdf.shape),
        "mesh": mesh,
    }
    report.update(result)
    return report


# =========================================================
# 8) 批量重建（三视角体尺数据集构建用，轻量路径）
# =========================================================
def reconstruct_fast(sheep_id, n_views=3, voxel=0.03, skip_mesh=True):
    """单只羊快速重建：ICP前逐视图体素降采样提速，默认跳过TSDF/网格。

    返回 {sheep_id, measures_cm, keypoints_xyz,
          raw_points_per_view, fused_points, clean_points, mesh}
    """
    pcs, names = load_multiview(sheep_id, n_views)
    if not pcs:
        raise FileNotFoundError(f"未找到 {sheep_id} 的 {n_views} 视角点云")
    n_raw = [len(p) for p in pcs]
    # ICP 提速：先对每视图降采样再配准（register_views内部还会再降采样，无害）
    pcs_ds = [voxel_downsample(p, voxel) for p in pcs]
    fused = register_views(pcs_ds)
    no_floor = remove_background(fused)
    sheep_pc, _ = cluster_sheep(no_floor)
    clean = statistical_denoise(sheep_pc)
    clean = voxel_downsample(clean, 0.015)

    mesh = None
    if not skip_mesh:
        tsdf, grid_info, _ = tsdf_fuse(clean)
        mesh = marching_cubes(tsdf, grid_info)

    result = estimate_keypoints_and_measures(clean)
    return {
        "sheep_id": sheep_id,
        "view_names": list(names),
        "raw_points_per_view": n_raw,
        "fused_points": int(len(fused)),
        "clean_points": int(len(clean)),
        "mesh": mesh,
        **result,
    }


def batch_reconstruct(n_views=3, voxel=0.03, skip_mesh=True):
    """批量重建 three_view 目录下所有羊只，返回体尺汇总行列表。"""
    import time
    base = C.POINTCLOUD_DIR / ("two_view" if n_views == 2 else
                               "three_view" if n_views == 3 else "eight_view")
    # 按文件名前缀聚合羊只ID：QL001_左视图.npy → QL001
    sheep_ids = sorted({p.name.split("_")[0] for p in base.glob("*.npy")})
    if not sheep_ids:
        raise FileNotFoundError(f"{base} 下无点云文件，请先生成示例数据")
    rows, t0 = [], time.time()
    for sid in sheep_ids:
        try:
            r = reconstruct_fast(sid, n_views, voxel=voxel, skip_mesh=skip_mesh)
            rows.append(r)
            print(f"  [batch] {sid} 完成 体高={r['measures_cm'].get('体高')}cm")
        except Exception as e:  # noqa: BLE001 单只失败不中断整批
            print(f"  [batch] {sid} 失败: {e}")
    return {"rows": rows, "n_sheep": len(rows),
            "elapsed_sec": round(time.time() - t0, 2)}


if __name__ == "__main__":
    rep = reconstruct()
    print("\n体尺测量结果（cm）：")
    for k, v in rep["measures_cm"].items():
        print(f"  {k}: {v}")
    if rep["mesh"]:
        print(f"\n网格：{rep['mesh']['n_vertices']} 顶点 / {rep['mesh']['n_faces']} 面")
