# -*- coding: utf-8 -*-
"""
示例数据生成器
=========================================================
在没有真实采集设备时，生成符合祁连藏羊数据结构的【示例数据】，
保证整套 Python/TensorFlow 流程在 Windows 笔记本 CPU 上可跑通。

注意：示例数据仅用于流程验证，字段结构与真实采集完全一致；
正式使用时将真实数据放入 data/raw 对应目录即可。
"""
import json
import numpy as np
import pandas as pd
from PIL import Image

import config as C


def _rng():
    return np.random.default_rng(C.RANDOM_SEED)


def generate_milk_records(n=120):
    """产奶记录表（含脏数据：缺失/异常/重复）"""
    rng = _rng()
    df = pd.DataFrame({
        "sheep_id": [f"QL{ i:03d}" for i in rng.integers(1, 83, n)],
        "date": pd.date_range("2026-03-01", periods=n, freq="10h").strftime("%Y-%m-%d"),
        "milk_yield_kg": np.round(rng.normal(0.85, 0.18, n), 3),     # 藏羊日挤奶量
        "fat_rate_pct": np.round(rng.normal(6.8, 0.9, n), 2),        # 乳脂率
        "protein_rate_pct": np.round(rng.normal(5.2, 0.6, n), 2),    # 乳蛋白率
        "parity": rng.integers(1, 6, n),
    })
    # 注入脏数据：缺失值
    for col in ["milk_yield_kg", "fat_rate_pct", "protein_rate_pct"]:
        df.loc[rng.choice(n, 4, replace=False), col] = np.nan
    # 注入异常值（3σ 外）
    df.loc[rng.choice(n, 3, replace=False), "milk_yield_kg"] = rng.uniform(5, 8, 3)
    df.loc[rng.choice(n, 2, replace=False), "fat_rate_pct"] = rng.uniform(20, 30, 2)
    # 注入重复行
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    path = C.RAW_DIR / "milk_records.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def generate_behavior_records(n=200):
    """行为传感器表：三轴加速度窗口标签（含脏数据）"""
    rng = _rng()
    labels = np.array(C.BEHAVIOR_CLASSES)
    # 每种行为的加速度特征中心
    centers = {
        "采食": (0.9, 0.4), "反刍": (0.3, 0.15), "站立": (0.2, 0.1),
        "卧息": (0.08, 0.05), "行走": (1.4, 0.7),
    }
    rows = []
    for i in range(n):
        lab = labels[rng.integers(0, 5)]
        m, s = centers[lab]
        seq = np.round(rng.normal(m, s, (C.SEQ_LEN, 3)), 4)
        rows.append({
            "record_id": f"B{i:04d}",
            "sheep_id": f"QL{rng.integers(1, 83):03d}",
            "label": lab,
            "seq_json": json.dumps(seq.tolist()),
        })
    df = pd.DataFrame(rows)
    df.loc[rng.choice(n, 5, replace=False), "seq_json"] = ""          # 缺失
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)              # 重复
    path = C.RAW_DIR / "behavior_records.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def generate_breeding_records(n=82):
    """育种/体尺记录表：日增重 + 10体尺 + 综合育种指数（含脏数据）"""
    rng = _rng()
    data = {"sheep_id": [f"QL{i:03d}" for i in range(1, n + 1)]}
    gain = np.round(rng.normal(165, 28, n), 1)
    data["daily_gain_g"] = gain
    # 体尺与日增重存在正相关（标准化后约0.3相关），符合真实生长规律
    zg = (gain - gain.mean()) / (gain.std() + 1e-8)
    base = {"体高": 68, "体长": 72, "胸深": 30, "胸围": 82, "十字部高": 70,
            "胸宽": 20, "腰宽": 18, "臀宽": 21, "管围": 7.5, "背宽": 19}
    for name in C.KEYPOINT_NAMES:
        vals = rng.normal(base[name], base[name] * 0.05, n)
        vals += 0.3 * zg * base[name] * 0.05  # 加入与日增重的相关成分
        data[name] = np.round(vals, 2)
    # 育种指数（与各项正相关，供模型回归学习）
    z = lambda a: (a - a.mean()) / (a.std() + 1e-8)
    idx = (0.35 * z(data["daily_gain_g"])
           + 0.20 * z(data["胸围"]) + 0.15 * z(data["体长"])
           + 0.15 * z(data["体高"]) + 0.15 * z(data["臀宽"]))
    data["breeding_index"] = np.round(100 + 12 * idx, 2)
    df = pd.DataFrame(data)
    df.loc[rng.choice(n, 4, replace=False), "胸围"] = np.nan
    df.loc[rng.choice(n, 2, replace=False), "daily_gain_g"] = rng.uniform(600, 900, 2)
    df = pd.concat([df, df.iloc[:2]], ignore_index=True)
    path = C.RAW_DIR / "breeding_records.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def generate_breed_images(per_class=24):
    """品种识别图像：按类别生成可区分的程序化纹理图（含标注框JSON）"""
    rng = _rng()
    palette = {
        "白藏羊": (248, 245, 238),   # 白藏羊（真实样本主类，合成仅作补充）
        "青海祁连藏羊": (235, 230, 220), "湖羊": (245, 240, 230),
        "萨能奶山羊": (225, 215, 200), "小尾寒羊": (240, 235, 240),
        "杜泊羊": (90, 85, 80),
    }
    out = C.IMAGE_DIR
    records = []
    for cls in C.BREED_CLASSES:
        cdir = out / cls
        cdir.mkdir(parents=True, exist_ok=True)
        base = np.array(palette[cls], dtype=np.float32)
        # 真实样本主类（白藏羊）跳过合成，只用真实图片
        if cls == "白藏羊":
            continue
        for i in range(per_class):
            img = rng.normal(0, 14, (*C.IMAGE_SIZE, 3)) + base
            # 叠加“羊体”椭圆亮斑，不同品种形状不同
            yy, xx = np.mgrid[0:C.IMAGE_SIZE[1], 0:C.IMAGE_SIZE[0]]
            cy, cx = 64 + rng.integers(-6, 7), 60 + rng.integers(-6, 7)
            ry, rx = (42, 30) if cls != "萨能奶山羊" else (48, 24)
            ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
            img[ellipse] += 25
            img = np.clip(img, 0, 255).astype(np.uint8)
            fname = f"{cls}_{i:03d}.jpg"
            Image.fromarray(img).save(cdir / fname, quality=90)
            records.append({"file": f"{cls}/{fname}", "label": cls})
    df = pd.DataFrame(records)
    path = C.RAW_DIR / "image_index.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def generate_pointclouds(n_views=3, n_points=2048, n_sheep=None):
    """多视角点云（每只羊 n_views 个视角），含地面点/离群噪声。
    视角差异模拟“相机标定后的小残差”：大角度由标定消除，ICP做精配准。
    n_sheep 默认取 DATASET_SPEC 的个体数（82），与育种记录羊只规模对齐。"""
    rng = _rng()
    out = C.POINTCLOUD_DIR / {2: "two_view", 3: "three_view", 8: "eight_view"}.get(n_views, "three_view")
    out.mkdir(parents=True, exist_ok=True)
    if n_sheep is None:
        n_sheep = C.DATASET_SPEC["n_individuals"]
    for sid in range(1, n_sheep + 1):
        # 每只羊有个体差异（体尺 ±5%）
        k = 1 + rng.normal(0, 0.04)
        for vi, vname in enumerate(C.VIEW_MODES[n_views]):
            # —— 羊体：躯干椭球（长0.72×宽0.20×胸深0.30），中心高0.55m ——
            theta = rng.uniform(0, 2 * np.pi, n_points)
            u = rng.uniform(-1, 1, n_points)
            rx, ry, rz = 0.36 * k, 0.10 * k, 0.15 * k
            x = rx * np.sqrt(1 - u ** 2) * np.cos(theta) + rng.normal(0, 0.005, n_points)
            y = ry * np.sqrt(1 - u ** 2) * np.sin(theta) + rng.normal(0, 0.005, n_points)
            z = rz * u + 0.55 + rng.normal(0, 0.005, n_points)
            # —— 4 条腿（小圆柱，落地），保证体高约 65-70cm ——
            leg_pts = []
            for lx, ly in [(0.22, 0.06), (0.22, -0.06), (-0.22, 0.06), (-0.22, -0.06)]:
                t = rng.uniform(0, 1, 120)
                a = rng.uniform(0, 2 * np.pi, 120)
                leg_pts.append(np.stack([
                    lx + rng.normal(0, 0.004, 120),
                    ly + 0.012 * np.cos(a) + rng.normal(0, 0.003, 120),
                    0.40 * t + 0.02 + 0.012 * np.sin(a),
                ], 1))
            body = np.concatenate([np.stack([x, y, z], 1)] + leg_pts, 0)
            # —— 标定残差：绕z小角度旋转 + 微小平移（ICP精配准对象） ——
            dang = np.deg2rad(rng.uniform(-5, 5))
            dr, dt = dang, rng.uniform(-0.02, 0.02, 2)
            R = np.array([[np.cos(dr), -np.sin(dr), 0],
                          [np.sin(dr), np.cos(dr), 0], [0, 0, 1]])
            body = body @ R.T
            body[:, 0] += dt[0]
            body[:, 1] += dt[1]
            # 地面点（RANSAC 待去除）
            floor = rng.uniform(-1.2, 1.2, (512, 3))
            floor[:, 2] = rng.normal(0, 0.008, 512)
            # 离群噪声（DBSCAN/去噪待去除）
            noise = rng.uniform(-1.5, 1.5, (80, 3))
            pc = np.concatenate([body, floor, noise], 0).astype(np.float32)
            np.save(out / f"QL{sid:03d}_{vname}.npy", pc)
    return out


def generate_annotation_export():
    """模拟前端“多视角标注”导出的 JSON 文件（放入 annotations 目录）"""
    rng = _rng()
    payload = {
        "collector": C.DATA_COLLECTOR,
        "view_mode": "三视角",
        "split": "训练70% / 验证20% / 测试10%",
        "keypoint_schema": C.KEYPOINT_NAMES,
        "views": [],
    }
    for vname in C.VIEW_MODES[3]:
        payload["views"].append({
            "view": vname,
            "image": f"QL001_{vname}.jpg",
            "image_size": {"width": 640, "height": 480},
            "boxes": [{"label": "藏羊个体",
                       "bbox": rng.integers(50, 400, 4).tolist(),
                       "color": "#4caf50"}],
            "keypoints": [{"label": kp, "x": int(rng.integers(100, 540)),
                           "y": int(rng.integers(100, 380)), "color": "#f44336"}
                          for kp in C.KEYPOINT_NAMES],
        })
    path = C.ANNOTATION_DIR / "qilian_tibetansheep_三视角_annotation_demo.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def generate_all():
    """生成全部示例数据"""
    print("=" * 60)
    print("开始生成示例数据（结构同真实采集）")
    print("=" * 60)
    paths = [
        ("产奶记录", generate_milk_records()),
        ("行为记录", generate_behavior_records()),
        ("育种/体尺记录", generate_breeding_records()),
        ("品种图像索引", generate_breed_images()),
    ]
    pc_dir = generate_pointclouds()
    anno_path = generate_annotation_export()
    for name, p in paths:
        print(f"  [OK] {name}: {p}")
    print(f"  [OK] 多视角点云目录: {pc_dir}")
    print(f"  [OK] 多视角标注JSON: {anno_path}")
    print("示例数据生成完毕。")


if __name__ == "__main__":
    generate_all()
