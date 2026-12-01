# -*- coding: utf-8 -*-
"""
点云数据清洗与标准化
=========================================================
对用户上传的原始点云文件（.npy / .ply / .pcd）执行：
  解析 → NaN剔除 → 去重 → ROI裁剪 → 统计去噪 → 体素降采样 → 标准化
输出清洗报告（各步骤点数、前后统计量）与可下载的 .npy 文件。

坐标约定：右手系，Z 轴朝上，单位米（与 src/pointcloud.py 一致）。
"""
import struct
from pathlib import Path

import numpy as np

# 复用已有的体素降采样与统计去噪（保证与多视角管线参数一致）
from src.pointcloud import voxel_downsample, statistical_denoise
import config as C

# 清洗结果输出目录
CLEAN_DIR = C.PROCESSED_DIR / "cleaned_pointclouds"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1) 点云文件解析（.npy / .ply / .pcd）
# =========================================================
def load_pointcloud_file(fp):
    """读取单个点云文件为 (N,3) float32 数组。

    支持格式
    --------
    .npy : numpy 数组，形状 (N,3) 仅XYZ 或 (N,6) XYZ+RGB/法线，自动取前3列
    .ply : ASCII 与 binary_little_endian，要求含 x/y/z 属性
    .pcd : ASCII（FIELDS 含 x/y/z）；二进制 PCD 暂不支持，提示转 ASCII

    返回
    ----
    (pc, fmt) : ndarray(N,3) float32, 格式标识字符串

    异常
    ----
    ValueError : 文件格式不支持 / 维度不合法 / 点数为 0
    """
    fp = Path(fp)
    ext = fp.suffix.lower()

    if ext == ".npy":
        arr = np.load(str(fp))
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f".npy 需为 N×3 或 N×6 数组，实际形状 {arr.shape}")
        return np.asarray(arr[:, :3], dtype=np.float32), "npy"

    if ext == ".ply":
        return _load_ply(fp), "ply"

    if ext == ".pcd":
        return _load_pcd(fp), "pcd"

    raise ValueError(f"不支持的文件格式：{ext}（仅支持 .npy/.ply/.pcd）")


def _load_ply(fp):
    """解析 PLY 文件（ASCII 或 binary_little_endian，仅取 x/y/z）。"""
    with open(fp, "rb") as f:
        # 解析头部（全部为 ASCII，直到 end_header）
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break
            if not line:
                raise ValueError("PLY 文件头不完整")

        fmt, n_vertices, xyz_idx, props = "ascii", 0, (0, 1, 2), []
        for line in header_lines:
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element vertex"):
                n_vertices = int(line.split()[2])
            elif line.startswith("property"):
                props.append(line.split()[-1])
        # 定位 x/y/z 在属性表中的列索引
        try:
            xyz_idx = (props.index("x"), props.index("y"), props.index("z"))
        except ValueError:
            raise ValueError("PLY 缺少 x/y/z 属性")

        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n_vertices, usecols=xyz_idx)
            return np.asarray(data, dtype=np.float32)

        if fmt == "binary_little_endian":
            # 简化处理：按 float32 属性解析（常见 RGB-D 导出格式）
            # 属性大小映射：uchar=1, short/ushort=2, float/int/uint=4, double=8
            size_map = {"char": 1, "uchar": 1, "int8": 1, "uint8": 1,
                        "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
                        "int": 4, "uint": 4, "float": 4, "float32": 4,
                        "double": 8, "float64": 8}
            types = []
            for line in header_lines:
                if line.startswith("property"):
                    parts = line.split()
                    types.append(size_map.get(parts[1], 4))
            stride = sum(types)
            raw = f.read(n_vertices * stride)
            # 解析每个顶点，只取 xyz
            pts = np.zeros((n_vertices, 3), dtype=np.float32)
            off = 0
            fmt_char = {1: "B", 2: "H", 4: "f", 8: "d"}
            for i in range(n_vertices):
                voff = 0
                vals = {}
                for j, (pname, sz) in enumerate(zip(props, types)):
                    val = struct.unpack_from("<" + fmt_char[sz], raw, off + voff)[0]
                    vals[pname] = val
                    voff += sz
                pts[i] = (vals["x"], vals["y"], vals["z"])
                off += stride
            return pts

        raise ValueError(f"暂不支持 PLY 格式：{fmt}")


def _load_pcd(fp):
    """解析 ASCII PCD 文件（FIELDS 含 x/y/z）。"""
    with open(fp, "r", encoding="ascii", errors="ignore") as f:
        fields, points, data_mode = [], 0, None
        for line in f:
            line = line.strip()
            if line.startswith("FIELDS"):
                fields = line.split()[1:]
            elif line.startswith("POINTS"):
                points = int(line.split()[1])
            elif line.startswith("DATA"):
                data_mode = line.split()[1]
                break
        if data_mode != "ascii":
            raise ValueError("暂仅支持 ASCII PCD，请用 CloudCompare 等工具转换为 ASCII")
        if not {"x", "y", "z"}.issubset(fields):
            raise ValueError("PCD FIELDS 缺少 x/y/z")
        idx = [fields.index(a) for a in ("x", "y", "z")]
        data = np.loadtxt(f, max_rows=points, usecols=idx)
        return np.asarray(data, dtype=np.float32)


# =========================================================
# 2) 统计工具
# =========================================================
def point_stats(pc):
    """计算点云统计量：点数、XYZ 均值/标准差/最小最大值（厘米，除点数外）。"""
    if len(pc) == 0:
        return {"count": 0}
    return {
        "count": int(len(pc)),
        "mean": np.round(pc.mean(0) * 100, 2).tolist(),   # cm
        "std": np.round(pc.std(0) * 100, 2).tolist(),
        "min": np.round(pc.min(0) * 100, 2).tolist(),
        "max": np.round(pc.max(0) * 100, 2).tolist(),
        "span": np.round((pc.max(0) - pc.min(0)) * 100, 2).tolist(),
    }


# =========================================================
# 3) 清洗与标准化主管线
# =========================================================
def clean_pipeline(pc, voxel=0.02, denoise_k=8, denoise_std=2.5,
                   roi_range=2.0, standardize="center_unit"):
    """点云清洗 + 标准化六步管线。

    参数
    ----
    pc           : (N,3) 原始点云（米）
    voxel        : 体素降采样尺寸（米），<=0 表示不降采样
    denoise_k    : 统计去噪邻域点数
    denoise_std  : 统计去噪标准差倍数阈值（超过 μ+kσ 判为噪声）
    roi_range    : ROI 立方体半边长（米），距原点超此范围的点剔除；<=0 跳过
    standardize  : 标准化方式
                   "center_unit" 质心居中 + 单位球缩放（推荐，尺度不变）
                   "zscore"      各轴零均值单位方差
                   "minmax"      各轴归一化到 [0,1]
                   "none"        不做标准化（仅平移质心仍保留真实尺度）

    返回
    ----
    {
      "clean":   (M,3) 清洗后点云,
      "report":  {各步骤剔除点数、前后统计量、标准化参数},
    }

    推理逻辑
    --------
    每一步只做一件事并记录点数变化，形成可解释的清洗链条：
      非法值（NaN/Inf）→ 完全重复点 → ROI 范围外点 → 统计离群噪声
      → 体素均匀降采样 → 标准化（记录反变换参数，保证结果可复现）
    """
    report = {"steps": []}
    n0 = len(pc)

    # Step 1：剔除 NaN / Inf（传感器丢帧或解析错误产生）
    valid = np.isfinite(pc).all(axis=1)
    pc = pc[valid]
    # “清洗前”统计：点数按原始文件计，几何量按有效点计（避免 NaN 污染报告）
    before_stats = point_stats(pc)
    before_stats["count"] = n0
    report["before"] = before_stats
    report["steps"].append({"step": "1.非法值剔除(NaN/Inf)",
                            "removed": int(n0 - len(pc)), "kept": len(pc)})

    # Step 2：去重（同一坐标的重复扫描点会偏置密度估计）
    n = len(pc)
    pc = np.unique(pc, axis=0)
    report["steps"].append({"step": "2.重复点去重",
                            "removed": int(n - len(pc)), "kept": len(pc)})

    # Step 3：ROI 裁剪（养殖通道通常 ≤ 2m，超出视为背景误采）
    if roi_range and roi_range > 0:
        n = len(pc)
        inside = np.abs(pc - pc.mean(0)).max(axis=1) < roi_range
        pc = pc[inside]
        report["steps"].append({"step": f"3.ROI裁剪(±{roi_range}m)",
                                "removed": int(n - len(pc)), "kept": len(pc)})
    else:
        report["steps"].append({"step": "3.ROI裁剪(跳过)", "removed": 0, "kept": len(pc)})

    # Step 4：统计离群去噪（邻域平均距离 > μ+kσ 的点判为飞点）
    n = len(pc)
    pc = statistical_denoise(pc, k=denoise_k, std_ratio=denoise_std)
    report["steps"].append({"step": f"4.统计去噪(k={denoise_k},{denoise_std}σ)",
                            "removed": int(n - len(pc)), "kept": len(pc)})

    # Step 5：体素降采样（统一密度，减小后续计算量，每体素取质心）
    if voxel and voxel > 0:
        n = len(pc)
        pc = voxel_downsample(pc, voxel)
        report["steps"].append({"step": f"5.体素降采样({voxel}m)",
                                "removed": int(n - len(pc)), "kept": len(pc)})
    else:
        report["steps"].append({"step": "5.体素降采样(跳过)", "removed": 0, "kept": len(pc)})

    # Step 6：标准化（记录参数，便于反标准化还原真实坐标）
    # 空点云保护：所有点被剔除时直接返回，避免空数组 max()/归一化崩溃
    if len(pc) == 0:
        report["steps"].append({"step": f"6.标准化({standardize})",
                                "removed": 0, "kept": 0})
        report["after"] = point_stats(pc)
        report["total_removed"] = int(n0)
        report["standardization"] = {"method": standardize,
                                     "center_cm": [0.0, 0.0, 0.0]}
        return {"clean": pc.astype(np.float32), "report": report}

    center = pc.mean(0)
    pc = pc - center  # 质心居中
    std_params = {"method": standardize, "center_cm": np.round(center * 100, 2).tolist()}
    if standardize == "center_unit":
        scale = float(np.linalg.norm(pc, axis=1).max()) or 1.0
        pc = pc / scale
        std_params["scale"] = round(scale, 6)  # 还原：p*scale+center
    elif standardize == "zscore":
        std = pc.std(0)
        std[std == 0] = 1.0
        pc = pc / std
        std_params["std_cm"] = np.round(std * 100, 2).tolist()
    elif standardize == "minmax":
        mn, mx = pc.min(0), pc.max(0)
        rng = np.where(mx - mn == 0, 1.0, mx - mn)
        pc = (pc - mn) / rng
        std_params["min_cm"] = np.round(mn * 100, 2).tolist()
        std_params["range_cm"] = np.round(rng * 100, 2).tolist()
    report["steps"].append({"step": f"6.标准化({standardize})",
                            "removed": 0, "kept": len(pc)})

    report["after"] = point_stats(pc)
    report["total_removed"] = int(n0 - len(pc))
    report["standardization"] = std_params
    return {"clean": pc.astype(np.float32), "report": report}


def save_cleaned(pc, original_name):
    """将清洗后点云保存为 .npy，返回 (文件名, 绝对路径)。"""
    stem = Path(original_name).stem
    out_name = f"{stem}_cleaned.npy"
    out_path = CLEAN_DIR / out_name
    np.save(str(out_path), pc)
    return out_name, str(out_path)
