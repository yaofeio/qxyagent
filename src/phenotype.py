# -*- coding: utf-8 -*-
"""
白藏羊真实表型数据（成年母羊档案卡）加载与综合育种指数计算
=========================================================
数据来源：青海省海北州祁连县 3 个家庭牧场成年母羊档案卡
          （觉太日 / 才昂仁增 / 瓦日尕秀喇叭），共 152 条记录，1 条信息缺失。
字段均为档案卡实测值，无人工代理量（10 项表型）：
  毛辫长(cm)、体重(kg)、体高(cm)、体斜长(cm)、胸围(cm)、
  腹围(cm)、胸深(cm)、胸宽(cm)、管围(cm)、尻宽(cm)
年龄(岁) 单独留存，仅作群体描述与参考，不进入选择指数。

综合育种指数（毛肉兼用选择指数）：
  对各性状在群体内标准化后按经验权重加权：
    体重 0.26、胸围 0.17、体高 0.12、体斜长 0.12、毛辫长 0.10、
    胸深 0.08、腹围 0.06、尻宽 0.05、胸宽 0.02、管围 0.02
  index = 100 + 12 × Σ(w_i × z_i)
  权重依据：白藏羊为毛肉兼用型（高原型藏羊呈毛辫结构，所产羊毛即“西宁毛”），
  故体重、胸围（产肉与体格）权重最高，毛辫长（产毛性能）单列 0.10，
  其余体尺按骨架与后躯发育程度递减（青海省畜禽品种志，1983；
  祁连县畜牧兽医站品种培优资料，2025）。
"""
import json

import numpy as np
import pandas as pd

import config as C

PHENO_CSV = C.RAW_DIR / "白藏羊表型数据.csv"
PHENO_SOURCE_XLSX = r"D:\project\sheep\原数据\档案卡\白藏羊表型数据.xlsx"
PHENO_SOURCE = "青海省海北州祁连县家庭牧场白藏羊成年母羊档案卡（152 只）"

# 与档案卡字段一一对应的 10 项表型（年龄单独留存，不进入指数）
FEATURES = ["毛辫长(cm)", "体重(kg)", "体高(cm)", "体斜长(cm)", "胸围(cm)",
            "腹围(cm)", "胸深(cm)", "胸宽(cm)", "管围(cm)", "尻宽(cm)"]
FEATURE_LABELS = ["毛辫长", "体重", "体高", "体斜长", "胸围",
                  "腹围", "胸深", "胸宽", "管围", "尻宽"]
AGE_COLUMN = "年龄"

# 育种指数权重（标准化后加权，合计 1.00）
INDEX_WEIGHTS = {
    "体重(kg)": 0.26, "胸围(cm)": 0.17, "体高(cm)": 0.12,
    "体斜长(cm)": 0.12, "毛辫长(cm)": 0.10, "胸深(cm)": 0.08,
    "腹围(cm)": 0.06, "尻宽(cm)": 0.05, "胸宽(cm)": 0.02, "管围(cm)": 0.02,
}


def copy_source_to_csv(force=False):
    """把外部 Excel 落盘为项目内 CSV，保证训练可复现（数据来源随文件留存）。"""
    if PHENO_CSV.exists() and not force:
        return PHENO_CSV
    df = pd.read_excel(PHENO_SOURCE_XLSX)
    df.to_csv(PHENO_CSV, index=False, encoding="utf-8-sig")
    return PHENO_CSV


def load_phenotype(force_copy=False):
    """读取白藏羊表型数据，剔除关键字段缺失的行。"""
    path = copy_source_to_csv(force_copy)
    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    df["个体号"] = df["个体号"].astype(int)
    return df


def add_selection_index(df):
    """按群体标准化加权计算综合育种指数（均值≈100、标准差≈12）。"""
    z = {}
    for col in INDEX_WEIGHTS:
        std = df[col].std(ddof=0)
        z[col] = (df[col] - df[col].mean()) / (std + 1e-8)
    score = sum(w * z[c] for c, w in INDEX_WEIGHTS.items())
    df = df.copy()
    df["breeding_index"] = np.round(100 + 12 * score, 2)
    return df


def split_70_20_10(df, seed=C.RANDOM_SEED):
    """按 70/20/10 划分训练/验证/测试集。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_tr = int(round(len(df) * 0.70))
    n_va = int(round(len(df) * 0.20))
    return (df.iloc[idx[:n_tr]].reset_index(drop=True),
            df.iloc[idx[n_tr:n_tr + n_va]].reset_index(drop=True),
            df.iloc[idx[n_tr + n_va:]].reset_index(drop=True))


def reference_ranges(df):
    """各性状的群体参考区间（P10 / P50 / P90），供品种识别模块做体尺符合度校验。"""
    out = {}
    for col, label in zip(FEATURES, FEATURE_LABELS):
        unit = "kg" if col == "体重(kg)" else "cm"
        out[label] = {
            "p10": round(float(df[col].quantile(0.10)), 2),
            "p50": round(float(df[col].quantile(0.50)), 2),
            "p90": round(float(df[col].quantile(0.90)), 2),
            "unit": unit,
        }
    if AGE_COLUMN in df.columns:
        out["年龄"] = {
            "p10": round(float(df[AGE_COLUMN].quantile(0.10)), 2),
            "p50": round(float(df[AGE_COLUMN].quantile(0.50)), 2),
            "p90": round(float(df[AGE_COLUMN].quantile(0.90)), 2),
            "unit": "岁",
        }
    return out


def index_thresholds(df):
    """育种等级阈值（按真实群体分位数）。"""
    return {
        "特级": round(float(df["breeding_index"].quantile(0.85)), 2),
        "一级": round(float(df["breeding_index"].quantile(0.60)), 2),
        "二级": round(float(df["breeding_index"].quantile(0.30)), 2),
    }


def build_meta(df):
    """训练后写入模型的元信息（特征、标准化参数、参考区间、阈值、来源）。"""
    return {
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "reference_ranges": reference_ranges(df),
        "index_thresholds": index_thresholds(df),
        "index_percentiles": {
            "p10": round(float(df["breeding_index"].quantile(0.10)), 2),
            "p50": round(float(df["breeding_index"].quantile(0.50)), 2),
            "p90": round(float(df["breeding_index"].quantile(0.90)), 2),
        },
        "n_records": int(len(df)),
        "source": PHENO_SOURCE,
    }


def save_meta(meta, filename="breeding_v4_real_meta.json"):
    path = C.MODEL_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


def load_meta(filename="breeding_v4_real_meta.json"):
    path = C.MODEL_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
