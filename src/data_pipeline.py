# -*- coding: utf-8 -*-
"""
数据流水线：汇总 → 清洗整理 → 形成数据集
=========================================================
1) aggregate_raw_data()   汇总 data/raw 下全部采集数据
2) clean_dataframe()      缺失/异常(3σ)/重复/类型统一 清洗
3) build_datasets()       按 训练70% / 验证20% / 测试10% 划分并落盘

采集单位：甘肃农业大学信息科学技术学院
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as C


# =========================================================
# 第一部分：数据汇总
# =========================================================
def aggregate_raw_data():
    """汇总 data/raw 下所有采集数据，返回汇总字典与汇总报告 DataFrame"""
    summary = {}

    # 1) 表格类数据
    for key, fname in [("milk", "milk_records.csv"),
                       ("behavior", "behavior_records.csv"),
                       ("breeding", "breeding_records.csv"),
                       ("image_index", "image_index.csv")]:
        path = C.RAW_DIR / fname
        summary[key] = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()

    # 2) 图像数据（按品种目录统计）
    img_records = []
    if C.IMAGE_DIR.exists():
        for cls_dir in sorted(p for p in C.IMAGE_DIR.iterdir() if p.is_dir()):
            for fp in sorted(cls_dir.glob("*.jpg")) + sorted(cls_dir.glob("*.jpeg")):
                img_records.append({"path": str(fp), "label": cls_dir.name, "name": fp.name})
    summary["images"] = pd.DataFrame(img_records)

    # 3) 多视角点云（.npy）
    pc_files = sorted(C.POINTCLOUD_DIR.rglob("*.npy")) if C.POINTCLOUD_DIR.exists() else []
    summary["pointclouds"] = pd.DataFrame(
        [{"path": str(p), "name": p.stem} for p in pc_files])

    # 4) 多视角标注 JSON（前端图片标注模块导出）
    anno_files = sorted(C.ANNOTATION_DIR.glob("*.json")) if C.ANNOTATION_DIR.exists() else []
    annotations = []
    for af in anno_files:
        with open(af, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for view in payload.get("views", []):
            annotations.append({
                "json_file": af.name,
                "view_mode": payload.get("view_mode", ""),
                "view": view.get("view", ""),
                "image": view.get("image", ""),
                "n_boxes": len(view.get("boxes", [])),
                "n_keypoints": len(view.get("keypoints", [])),
            })
    summary["annotations"] = pd.DataFrame(annotations)

    # 汇总报告
    report_rows = [
        ("产奶记录", len(summary["milk"])),
        ("行为记录", len(summary["behavior"])),
        ("育种/体尺记录", len(summary["breeding"])),
        ("品种图像", len(summary["images"])),
        ("多视角点云", len(summary["pointclouds"])),
        ("多视角标注(视角条目)", len(summary["annotations"])),
    ]
    report = pd.DataFrame(report_rows, columns=["数据类型", "记录数"])
    report["采集单位"] = C.DATA_COLLECTOR
    return summary, report


# =========================================================
# 第二部分：数据清洗整理
# =========================================================
def clean_dataframe(df, numeric_cols=None, name="table"):
    """
    通用表格清洗：
      ① 去除完全重复行
      ② 数值列类型统一为 float
      ③ 缺失值统计 + 中位数填充（记录缺失率）
      ④ 异常值：均值 ± 3σ 截断（std=0 或非有限值时跳过，避免退化）
    返回：清洗后 df 与清洗报告 dict
    """
    stats = {"name": name, "raw_rows": len(df)}
    if df.empty:
        stats.update(drop_dup=0, missing_filled=0, outliers_clipped=0)
        return df, stats

    # ① 去重
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["drop_dup"] = before - len(df)

    # ② 数值列类型统一
    if numeric_cols is None:
        numeric_cols = [c for c in df.columns
                        if df[c].dtype == object and df[c].str.match(r"^-?\d+(\.\d+)?$").mean() > 0.8]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ③ 缺失值处理
    miss_total = int(df[numeric_cols].isna().sum().sum()) if numeric_cols else 0
    miss_detail = {c: int(df[c].isna().sum()) for c in numeric_cols
                   if c in df.columns and df[c].isna().sum() > 0}
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    stats["missing_filled"] = miss_total
    stats["missing_detail"] = miss_detail

    # ④ 异常值 3σ 截断（防御 std=0 / 非有限）
    n_clip = 0
    for col in numeric_cols:
        if col not in df.columns:
            continue
        mu, sd = df[col].mean(), df[col].std()
        if not np.isfinite(sd) or sd == 0:
            continue
        lo, hi = mu - 3 * sd, mu + 3 * sd
        mask = (df[col] < lo) | (df[col] > hi)
        n_clip += int(mask.sum())
        df[col] = df[col].clip(lo, hi)
    stats["outliers_clipped"] = n_clip
    stats["clean_rows"] = len(df)
    return df, stats


def clean_behavior(df):
    """行为表清洗：剔除空序列，展开 JSON 为三维数组"""
    stats = {"name": "behavior", "raw_rows": len(df)}
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["drop_dup"] = before - len(df)
    seqs, labels, ids = [], [], []
    bad = 0
    for _, row in df.iterrows():
        raw = str(row.get("seq_json", ""))
        if not raw or raw == "nan":
            bad += 1
            continue
        try:
            seq = np.array(json.loads(raw), dtype=np.float32)
            if seq.shape != (C.SEQ_LEN, C.SEQ_FEATURES):
                bad += 1
                continue
        except (json.JSONDecodeError, ValueError):
            bad += 1
            continue
        # 3σ 截断（窗口内）
        sd = seq.std()
        if np.isfinite(sd) and sd > 0:
            seq = np.clip(seq, seq.mean() - 3 * sd, seq.mean() + 3 * sd)
        seqs.append(seq)
        labels.append(row["label"])
        ids.append(row.get("sheep_id", ""))
    stats["bad_seq_removed"] = bad
    stats["clean_rows"] = len(seqs)
    return (np.array(seqs, dtype=np.float32), np.array(labels), np.array(ids)), stats


def validate_annotations(anno_df):
    """标注数据校验：框数量、关键点完整性（必须覆盖10关键点schema）"""
    report = {"name": "annotations", "view_entries": len(anno_df)}
    if anno_df.empty:
        report["valid"] = 0
        return report
    report["total_boxes"] = int(anno_df["n_boxes"].sum())
    report["total_keypoints"] = int(anno_df["n_keypoints"].sum())
    report["valid"] = int((anno_df["n_keypoints"] >= C.DATASET_SPEC["n_keypoints"]).sum())
    return report


# =========================================================
# 第三部分：形成数据集（70/20/10）
# =========================================================
def _split_70_20_10(df_or_arr, stratify=None):
    """按 70/10 先切出 test，再从 70+20 中按 7:2 切 train/val。
    入参可为 DataFrame 或 ndarray，仅用其长度生成样本索引。"""
    idx = np.arange(len(df_or_arr))
    strat = stratify
    idx_trainval, idx_test = train_test_split(
        idx, test_size=0.10, random_state=C.RANDOM_SEED,
        stratify=strat if strat is not None else None)
    if strat is not None:
        strat_tv = strat[idx_trainval]
    else:
        strat_tv = None
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.20 / 0.90, random_state=C.RANDOM_SEED,
        stratify=strat_tv)
    return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)


def _load_image(path):
    img = Image.open(path).convert("RGB").resize(C.IMAGE_SIZE)
    return np.asarray(img, dtype=np.float32) / 255.0


def build_datasets(summary):
    """对全部数据完成清洗+划分，落盘 data/processed，并保存 meta"""
    out = C.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)
    all_stats = []

    # ---------- 产奶数据 ----------
    milk, st = clean_dataframe(
        summary["milk"].copy(),
        numeric_cols=["milk_yield_kg", "fat_rate_pct", "protein_rate_pct", "parity"],
        name="milk")
    all_stats.append(st)
    tr, va, te = _split_70_20_10(milk)
    milk.iloc[tr].to_csv(out / "milk_train.csv", index=False, encoding="utf-8-sig")
    milk.iloc[va].to_csv(out / "milk_val.csv", index=False, encoding="utf-8-sig")
    milk.iloc[te].to_csv(out / "milk_test.csv", index=False, encoding="utf-8-sig")

    # ---------- 育种/体尺数据 ----------
    breed_tab, st = clean_dataframe(
        summary["breeding"].copy(),
        numeric_cols=["daily_gain_g"] + C.KEYPOINT_NAMES + ["breeding_index"],
        name="breeding")
    all_stats.append(st)
    tr, va, te = _split_70_20_10(breed_tab)
    breed_tab.iloc[tr].to_csv(out / "breeding_train.csv", index=False, encoding="utf-8-sig")
    breed_tab.iloc[va].to_csv(out / "breeding_val.csv", index=False, encoding="utf-8-sig")
    breed_tab.iloc[te].to_csv(out / "breeding_test.csv", index=False, encoding="utf-8-sig")

    # ---------- 行为数据 ----------
    (X_beh, y_beh, _), st = clean_behavior(summary["behavior"])
    all_stats.append(st)
    tr, va, te = _split_70_20_10(X_beh, stratify=y_beh)
    np.savez_compressed(out / "behavior_dataset.npz",
                        X_train=X_beh[tr], y_train=y_beh[tr],
                        X_val=X_beh[va], y_val=y_beh[va],
                        X_test=X_beh[te], y_test=y_beh[te])

    # ---------- 品种图像数据 ----------
    img_df = summary["images"]
    st = {"name": "breed_images", "raw_rows": len(img_df)}
    if not img_df.empty:
        X = np.stack([_load_image(p) for p in img_df["path"]])
        y = np.array([C.BREED_CLASSES.index(l) for l in img_df["label"]], dtype=np.int32)
        st["clean_rows"] = len(X)
        tr, va, te = _split_70_20_10(X, stratify=y)
        np.savez_compressed(out / "breed_images_dataset.npz",
                            X_train=X[tr], y_train=y[tr],
                            X_val=X[va], y_val=y[va],
                            X_test=X[te], y_test=y[te])
    else:
        st["clean_rows"] = 0
    all_stats.append(st)

    # ---------- 标注校验 ----------
    all_stats.append(validate_annotations(summary["annotations"]))

    # ---------- 数据集 meta（强制标注来源与划分） ----------
    meta = dict(C.DATASET_META)
    meta.update({
        "cleaning_report": all_stats,
        "splits": {"train": "70%", "val": "20%", "test": "10%"},
        "files": {
            "milk": ["milk_train.csv", "milk_val.csv", "milk_test.csv"],
            "breeding": ["breeding_train.csv", "breeding_val.csv", "breeding_test.csv"],
            "behavior": "behavior_dataset.npz",
            "breed_images": "breed_images_dataset.npz",
        },
    })
    with open(out / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 汇总并保存清洗报告
    report_df = pd.DataFrame(all_stats)
    report_df.to_csv(out / "cleaning_report.csv", index=False, encoding="utf-8-sig")
    return report_df


def load_tabular_dataset(name):
    """加载清洗后的表格数据集，返回 (train, val, test) DataFrame"""
    return (pd.read_csv(C.PROCESSED_DIR / f"{name}_train.csv", encoding="utf-8-sig"),
            pd.read_csv(C.PROCESSED_DIR / f"{name}_val.csv", encoding="utf-8-sig"),
            pd.read_csv(C.PROCESSED_DIR / f"{name}_test.csv", encoding="utf-8-sig"))


def standardize_fit(train, cols):
    """在训练集上拟合标准化器（避免数据泄漏）"""
    scaler = StandardScaler()
    scaler.fit(train[cols].values)
    return scaler


def build_body_measure_dataset(rows):
    """将三视角批量重建的体尺结果按 70/20/10 划分并落盘，更新 dataset_meta.json。

    参数
    ----
    rows : list[dict]
        batch_reconstruct 返回的 rows，每项含 sheep_id / measures_cm / clean_points。

    返回
    ----
    dict : {"n_samples", "split": {"train","val","test"}, "files", "meta_path"}
    """
    out = C.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    flat = []
    for r in rows:
        rec = {"sheep_id": r["sheep_id"]}
        rec.update(r["measures_cm"])
        rec["n_views"] = len(r.get("view_names", [])) or 3
        rec["clean_points"] = r.get("clean_points", 0)
        flat.append(rec)
    df = pd.DataFrame(flat)

    # 全量
    df.to_csv(out / "body_measure_all.csv", index=False, encoding="utf-8-sig")

    # 70/20/10 划分（n小，无stratify）
    tr, va, te = _split_70_20_10(df)
    df.iloc[tr].to_csv(out / "body_measure_train.csv", index=False, encoding="utf-8-sig")
    df.iloc[va].to_csv(out / "body_measure_val.csv", index=False, encoding="utf-8-sig")
    df.iloc[te].to_csv(out / "body_measure_test.csv", index=False, encoding="utf-8-sig")

    # 更新 dataset_meta.json（存在则增量 update，不存在则以 DATASET_META 为底）
    meta_path = out / "dataset_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = dict(C.DATASET_META)
        meta["splits"] = {"train": "70%", "val": "20%", "test": "10%"}
    files = meta.get("files", {})
    files["body_measure"] = ["body_measure_train.csv", "body_measure_val.csv",
                             "body_measure_test.csv"]
    meta["files"] = files
    meta["body_measure"] = {
        "n_samples": int(len(df)),
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "collector": C.DATA_COLLECTOR,
        "pipeline": "三视角 ICP配准 + RANSAC地面检测 + DBSCAN聚类 + 几何体尺估计",
        "note": "已对齐育种记录羊只规模（82只），按 70/20/10 划分",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {"n_samples": int(len(df)),
            "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
            "files": files["body_measure"], "meta_path": str(meta_path)}


def run_pipeline():
    """一键执行：汇总 → 清洗 → 数据集"""
    print("=" * 60)
    print("数据汇总 → 清洗整理 → 数据集形成（70/20/10）")
    print("=" * 60)
    summary, agg = aggregate_raw_data()
    print("\n【数据汇总】")
    print(agg.to_string(index=False))

    print("\n【清洗整理 + 数据集划分】")
    report = build_datasets(summary)
    print(report.to_string(index=False))
    print("\n数据集已落盘：%s" % C.PROCESSED_DIR)
    print("元信息：dataset_meta.json（含70/20/10划分标注）")
    return summary, report


if __name__ == "__main__":
    run_pipeline()
