# -*- coding: utf-8 -*-
"""羊只产奶分析核心模块
=========================================================

面向实际生产使用的奶绵羊/奶山羊产奶分析库。与旧版"FCM + 固定权重打分"
相比，本模块把行业通行的乳品记录规范落成可复用代码：

标准乳折算
    · FPCM（乳脂乳蛋白校正乳，IDF/FAO 绵羊奶口径）
      FPCM = M × (0.337 + 0.116×F% + 0.060×P%)
    · FCM4（4% 乳脂标准乳，奶牛口径，保留用于横向比较）
      FCM4 = 0.4×M + 15×(F/100)×M

泌乳曲线（test-day 记录拟合，参照 R 包 LactCurveModels 的模型族）
    · Wood (1967)      y = a·t^b·e^(−c·t)
    · Wilmink (1987)   y = a + b·e^(−k·t) + c·t
    由曲线导出高峰日产、达峰天数、泌乳持续力与 305 天产奶量。

体细胞评分
    · SCS = log2(SCC/1000) + 3（SCC 单位为千个/mL，ICAR 口径）

综合评分
    按文献参考区间做"区间打分"（落在最优带内 100 分，偏离带外平滑衰减），
    再按维度加权，全部分项分值可解释、可追溯，避免拍脑袋阈值。

参考依据
    · LactCurveModels (venkatesanraja, GitHub)
    · Wood, P.D.P. (1967) Nature 216:164-165
    · Wilmink, J.B.M. (1987) Livest. Prod. Sci. 17:251-263
    · ICAR 乳品记录规范；IDF 绵羊/山羊乳能量校正公式
    · 奶绵羊乳成分常见区间：乳脂 5.5~8.5%，乳蛋白 4.5~6.5%，乳糖 4.0~5.2%
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# NumPy 2.x 将 trapz 更名为 trapezoid，这里做兼容以免运行期弃用告警
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")

# =========================================================
# 1) 参考区间（文献值，便于解释与校验）
# =========================================================
# 每项: (下限, 最优下限, 最优上限, 上限)
# 低于下限 / 高于上限 → 视为测量异常（数据质量告警）；
# 位于 [最优下限, 最优上限] → 满分；两端线性衰减。
REFERENCE_BANDS: Dict[str, Tuple[float, float, float, float]] = {
    # 奶绵羊单日产奶量：藏羊 0.3~1.2，奶用品种 1.5~3.0，极高个体到 4.0
    "milk_yield_kg": (0.10, 0.80, 3.20, 6.00),
    # 绵羊乳脂率普遍高于牛乳
    "fat_rate_pct": (2.00, 5.50, 8.50, 12.00),
    "protein_rate_pct": (3.00, 4.50, 6.50, 8.00),
    "lactose_pct": (2.50, 4.30, 5.30, 7.00),
}

# 综合评分的维度权重（维度缺失时自动重新归一化）
DIMENSION_WEIGHTS: Dict[str, float] = {
    "yield": 0.40,    # 产量
    "fat": 0.20,      # 乳脂
    "protein": 0.25,  # 乳蛋白
    "quality": 0.15,  # 乳糖 + 体细胞
}

# 体细胞参考：千个/mL
SCC_GOOD_K = 500.0        # ≤50 万/mL 视为健康
SCC_WARN_K = 1000.0       # ≥100 万/mL 提示乳腺炎风险

# 数据质量校验的硬边界（明显超出即判为录入错误）
_PLAUSIBLE = {
    "milk_yield_kg": (0.05, 8.0),
    "fat_rate_pct": (1.0, 15.0),
    "protein_rate_pct": (2.0, 10.0),
    "lactose_pct": (1.5, 8.0),
    "scc_k": (0.0, 10000.0),
    "parity": (1, 12),
    "dim": (1, 400),
}


# =========================================================
# 2) 数据结构与校验
# =========================================================
@dataclass
class MilkSample:
    """一次（单日/单次）产奶测定记录。

    必填：日产奶量、乳脂率、乳蛋白率；乳糖率、体细胞数、胎次、泌乳天数为
    可选项，缺失时相应维度不参与评分（但不会导致报错）。
    """

    milk_yield_kg: float
    fat_rate_pct: float
    protein_rate_pct: float
    sheep_id: str = "未命名"
    lactose_pct: Optional[float] = None
    scc_k: Optional[float] = None       # 体细胞数，千个/mL
    parity: Optional[int] = None        # 胎次
    dim: Optional[int] = None           # 泌乳天数 Days In Milk

    def validate(self) -> List[str]:
        """返回数据质量告警（空列表表示通过）。

        生产环境不应静默接受明显错误的数据（例如乳脂率 30%），因此先做
        合理性校验并给出可读告警，再由调用方决定是否继续分析。
        """
        warnings: List[str] = []
        for key, (lo, hi) in _PLAUSIBLE.items():
            val = getattr(self, key)
            if val is None:
                continue
            if not isinstance(val, (int, float)) or math.isnan(float(val)):
                warnings.append(f"{key} 不是有效数值，已忽略该项")
                continue
            if val < lo or val > hi:
                warnings.append(
                    f"{key}={val:g} 超出合理范围 [{lo:g}, {hi:g}]，请核实录入")
        if self.scc_k is not None and self.scc_k >= SCC_WARN_K:
            warnings.append(f"体细胞数 {self.scc_k:g} 千/mL 偏高，提示乳腺炎风险")
        return warnings


# =========================================================
# 3) 标准乳折算
# =========================================================
def fpcm(milk_yield_kg: float, fat_pct: float, protein_pct: float) -> float:
    """乳脂乳蛋白校正乳（FPCM，kg）——绵羊/山羊乳国际通用口径。

    FPCM = M × (0.337 + 0.116·F% + 0.060·P%)
    """
    return milk_yield_kg * (0.337 + 0.116 * fat_pct + 0.060 * protein_pct)


def fcm_4pct(milk_yield_kg, fat_rate_pct):
    """4% 乳脂标准乳（FCM4，kg）：奶牛口径，保留做横向比较。

    FCM4 = 0.4·M + 15·(F/100)·M
    兼容标量或 numpy 数组输入。
    """
    m = np.asarray(milk_yield_kg, dtype=np.float64)
    f = np.asarray(fat_rate_pct, dtype=np.float64)
    out = 0.4 * m + 15.0 * (f / 100.0) * m
    return float(out) if out.ndim == 0 else out


def somatic_cell_score(scc_k: float) -> float:
    """体细胞评分 SCS = log2(SCC/1000) + 3（SCC 千个/mL）。"""
    return math.log2(max(scc_k, 1.0) / 1000.0) + 3.0


# =========================================================
# 4) 区间打分
# =========================================================
def band_score(value: float, band: Tuple[float, float, float, float]) -> float:
    """区间打分（0~100）：最优带内满分，向两侧线性衰减到 0。"""
    lo, b_lo, b_hi, hi = band
    if value is None or math.isnan(value):
        return float("nan")
    if b_lo <= value <= b_hi:
        return 100.0
    if value < b_lo:
        return float(np.clip(100.0 * (value - lo) / max(b_lo - lo, 1e-9), 0, 100))
    return float(np.clip(100.0 * (hi - value) / max(hi - b_hi, 1e-9), 0, 100))


def _scc_score(scc_k: float) -> float:
    """体细胞得分：≤50 万/mL 满分，1e6 附近急剧下降。"""
    if scc_k <= SCC_GOOD_K:
        return 100.0
    if scc_k >= SCC_WARN_K:
        return 20.0
    t = (scc_k - SCC_GOOD_K) / (SCC_WARN_K - SCC_GOOD_K)
    return float(100.0 - 80.0 * t)


# =========================================================
# 5) 泌乳曲线模型
# =========================================================
def wood_curve(t: Sequence[float], a: float, b: float, c: float) -> np.ndarray:
    """Wood (1967) 泌乳曲线：y = a·t^b·e^(−c·t)。"""
    t = np.asarray(t, dtype=np.float64)
    t = np.clip(t, 1e-6, None)
    return a * np.power(t, b) * np.exp(-c * t)


def wilmink_curve(t: Sequence[float], a: float, b: float, c: float,
                  k: float = 0.05) -> np.ndarray:
    """Wilmink (1987) 泌乳曲线：y = a + b·e^(−k·t) + c·t。"""
    t = np.asarray(t, dtype=np.float64)
    return a + b * np.exp(-k * t) + c * t


def fit_wood(dim: np.ndarray, yield_kg: np.ndarray) -> Optional[Dict[str, float]]:
    """拟合 Wood 曲线。

    对 y = a·t^b·e^(−c·t) 取对数得线性模型 ln y = ln a + b·ln t − c·t，
    用最小二乘直接求解，数值稳定且无需迭代初值。
    """
    t = np.clip(np.asarray(dim, dtype=np.float64), 1.0, None)
    y = np.asarray(yield_kg, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    if ok.sum() < 4:
        return None
    t, y = t[ok], y[ok]
    A = np.column_stack([np.ones_like(t), np.log(t), -t])
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    a, b, c = math.exp(coef[0]), float(coef[1]), float(coef[2])
    if not (0 < a < 1e3) or not (-20 < b < 20) or not (-1 < c < 1):
        return None
    pred = wood_curve(t, a, b, c)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    r2 = float(1 - np.sum((pred - y) ** 2) /
               max(np.sum((y - y.mean()) ** 2), 1e-12))
    return {"a": a, "b": b, "c": c, "rmse": rmse, "r2": r2}


def fit_wilmink(dim: np.ndarray, yield_kg: np.ndarray) -> Optional[Dict[str, float]]:
    """拟合 Wilmink 曲线（线性化：k 取常用 0.05 时对 [1, e^(−kt), t] 回归）。

    进一步对若干 k 做网格搜索，取残差最小者，兼顾精度与稳定性。
    """
    t = np.asarray(dim, dtype=np.float64)
    y = np.asarray(yield_kg, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(y) & (t > 0)
    if ok.sum() < 4:
        return None
    t, y = t[ok], y[ok]
    best = None
    for k in (0.01, 0.03, 0.05, 0.08, 0.12, 0.20):
        A = np.column_stack([np.ones_like(t), np.exp(-k * t), t])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"a": float(coef[0]), "b": float(coef[1]),
                    "c": float(coef[2]), "k": k, "rmse": rmse,
                    "r2": float(1 - np.sum((pred - y) ** 2) /
                                max(np.sum((y - y.mean()) ** 2), 1e-12))}
    return best


def analyze_lactation(records: Iterable[Dict]) -> Dict:
    """由 test-day 记录拟合泌乳曲线并导出生产指标。

    参数
    ----
    records: 可迭代字典，每项至少含 {"dim": 泌乳天数, "milk_yield_kg": 日产奶量}

    返回
    ----
    dict: 模型名、参数、R²、高峰日产、达峰天数、持续力(%)、305 天产奶量(kg)、
          曲线采样点（供前端绘图）。样本不足时 curve=None 并给出提示。
    """
    rows = []
    for r in records:
        try:
            d = float(r.get("dim"))
            y = float(r.get("milk_yield_kg"))
        except (TypeError, ValueError):
            continue
        if d > 0 and y > 0:
            rows.append((d, y))
    if len(rows) < 4:
        return {"curve": None, "n_records": len(rows),
                "message": "test-day 记录不足 4 条，无法拟合泌乳曲线"}

    arr = np.array(rows, dtype=np.float64)
    dim, y = arr[:, 0], arr[:, 1]

    wood = fit_wood(dim, y)
    wilm = fit_wilmink(dim, y)
    candidates = []
    if wood:
        candidates.append(("Wood", wood, lambda tt: wood_curve(tt, wood["a"], wood["b"], wood["c"])))
    if wilm:
        candidates.append(("Wilmink", wilm,
                           lambda tt: wilmink_curve(tt, wilm["a"], wilm["b"], wilm["c"], wilm["k"])))
    if not candidates:
        return {"curve": None, "n_records": len(rows), "message": "曲线拟合失败，记录波动过大"}
    name, params, fn = min(candidates, key=lambda x: x[1]["rmse"])

    grid = np.arange(1, 306, dtype=np.float64)
    curve_y = np.clip(fn(grid), 0, None)
    peak_i = int(np.argmax(curve_y))
    peak_yield = float(curve_y[peak_i])
    days_to_peak = int(grid[peak_i])
    late = float(fn(np.array([280.0]))[0])
    persistency = 100.0 * late / peak_yield if peak_yield > 0 else float("nan")
    yield_305 = float(_trapezoid(curve_y, grid))

    return {
        "model": name,
        "params": {k: round(v, 4) for k, v in params.items()},
        "r2": round(float(params["r2"]), 4),
        "rmse": round(float(params["rmse"]), 4),
        "n_records": int(len(rows)),
        "peak_yield_kg": round(peak_yield, 3),
        "days_to_peak": days_to_peak,
        "persistency_pct": round(persistency, 1),
        "yield_305d_kg": round(yield_305, 1),
        "curve": {"dim": grid[::5].astype(int).tolist(),
                  "yield": np.round(curve_y[::5], 3).tolist()},
        "observed": {"dim": dim.astype(int).tolist(),
                     "yield": np.round(y, 3).tolist()},
        "message": "ok",
    }


# =========================================================
# 6) 综合评分与建议
# =========================================================
_LEVELS = ((80.0, "优秀"), (65.0, "良好"), (50.0, "中等"), (0.0, "待改善"))


def _level_of(score: float) -> str:
    for thr, name in _LEVELS:
        if score >= thr:
            return name
    return "待改善"


def _dimension_scores(s: MilkSample) -> Dict[str, float]:
    """逐维度打分；缺失维度记为 NaN。"""
    dims = {
        "yield": band_score(s.milk_yield_kg, REFERENCE_BANDS["milk_yield_kg"]),
        "fat": band_score(s.fat_rate_pct, REFERENCE_BANDS["fat_rate_pct"]),
        "protein": band_score(s.protein_rate_pct, REFERENCE_BANDS["protein_rate_pct"]),
    }
    quality_parts = []
    if s.lactose_pct is not None:
        quality_parts.append(band_score(s.lactose_pct, REFERENCE_BANDS["lactose_pct"]))
    if s.scc_k is not None:
        quality_parts.append(_scc_score(s.scc_k))
    dims["quality"] = float(np.mean(quality_parts)) if quality_parts else float("nan")
    return dims


def _advice(dims: Dict[str, float], s: MilkSample) -> str:
    """按最弱维度给出可执行建议（生产上比笼统话术更有用）。"""
    valid = {k: v for k, v in dims.items() if not math.isnan(v)}
    if not valid:
        return "数据不足，建议补充完整乳成分测定后再评估。"
    weakest, weakest_score = min(valid.items(), key=lambda kv: kv[1])
    tips = {
        "yield": "产奶量偏低：优先核查日粮能量与粗饲料品质，保证充足饮水，并排查隐性乳房炎与热应激。",
        "fat": "乳脂率偏低：适当提高粗饲料比例与有效纤维，避免精料过量导致瘤胃酸中毒。",
        "protein": "乳蛋白率偏低：提高日粮过瘤胃蛋白与可发酵能量供给，平衡氨基酸。",
        "quality": "乳品质待改善：关注体细胞数与乳糖水平，加强挤奶卫生与乳房健康管理。",
    }
    # 全部维度处于良好区间时给维持性建议，避免"满分却提示偏低"的矛盾表述
    if weakest_score >= 85:
        base = "各项指标均处于良好区间，保持当前饲喂与挤奶管理，定期复测乳成分即可。"
    else:
        base = tips[weakest]
    if s.scc_k is not None and s.scc_k >= SCC_WARN_K:
        base += "（体细胞数偏高，建议做 CMT 检测并请兽医复核）"
    if s.parity is not None and s.parity >= 4 and valid.get("yield", 100) < 70:
        base += " 高龄胎次个体产奶下降属正常，可结合育种价值决定去留。"
    return base


def analyze(sample: MilkSample) -> Dict:
    """单次产奶记录 → 结构化分析报告（API/Agent 共用入口）。"""
    warnings = sample.validate()
    dims = _dimension_scores(sample)

    # 缺失维度自动重新归一化权重
    wsum = sum(DIMENSION_WEIGHTS[k] for k, v in dims.items() if not math.isnan(v))
    if wsum <= 0:
        score = 0.0
    else:
        score = sum(DIMENSION_WEIGHTS[k] * v for k, v in dims.items()
                    if not math.isnan(v)) / wsum

    fcm = float(fcm_4pct(sample.milk_yield_kg, sample.fat_rate_pct))
    corrected = float(fpcm(sample.milk_yield_kg, sample.fat_rate_pct,
                           sample.protein_rate_pct))

    return {
        "sheep_id": sample.sheep_id,
        "milk_yield_kg": sample.milk_yield_kg,
        "fat_rate_pct": sample.fat_rate_pct,
        "protein_rate_pct": sample.protein_rate_pct,
        "lactose_pct": sample.lactose_pct,
        "scc_k": sample.scc_k,
        "parity": sample.parity,
        "dim": sample.dim,
        "fpcm": round(corrected, 3),
        "fcm": round(fcm, 3),
        "score": round(float(score), 1),
        "level": _level_of(float(score)),
        "dimensions": {k: (None if math.isnan(v) else round(float(v), 1))
                       for k, v in dims.items()},
        "weights": DIMENSION_WEIGHTS,
        "reference": {k: {"band": list(v)} for k, v in REFERENCE_BANDS.items()},
        "warnings": warnings,
        "advice": _advice(dims, sample),
        "model": "FPCM + 区间评分 + 泌乳曲线（LactCurveModels 口径）",
    }


# =========================================================
# 7) 批量打分（供模型训练标签复用，保持线上线下一致）
# =========================================================
def score_records(df) -> np.ndarray:
    """对 DataFrame 批量打分，列名与原始采集表一致。

    仅用产量/乳脂/乳蛋白三维（训练数据无乳糖与体细胞），权重按剩余维度
    重新归一化，与 analyze() 的口径完全一致，避免线上线下评分漂移。
    """
    y = df["milk_yield_kg"].to_numpy(dtype=np.float64)
    f = df["fat_rate_pct"].to_numpy(dtype=np.float64)
    p = df["protein_rate_pct"].to_numpy(dtype=np.float64)

    def _vec_band(x, band):
        lo, b_lo, b_hi, hi = band
        s = np.where(x < b_lo, 100.0 * (x - lo) / max(b_lo - lo, 1e-9),
                     np.where(x <= b_hi, 100.0,
                              100.0 * (hi - x) / max(hi - b_hi, 1e-9)))
        return np.clip(s, 0, 100)

    sy = _vec_band(y, REFERENCE_BANDS["milk_yield_kg"])
    sf = _vec_band(f, REFERENCE_BANDS["fat_rate_pct"])
    sp = _vec_band(p, REFERENCE_BANDS["protein_rate_pct"])
    total_w = DIMENSION_WEIGHTS["yield"] + DIMENSION_WEIGHTS["fat"] + DIMENSION_WEIGHTS["protein"]
    score = (DIMENSION_WEIGHTS["yield"] * sy +
             DIMENSION_WEIGHTS["fat"] * sf +
             DIMENSION_WEIGHTS["protein"] * sp) / total_w
    return np.clip(score, 0, 100).astype(np.float32)
