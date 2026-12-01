# -*- coding: utf-8 -*-
"""生长预测与出栏测算
=========================================================

以 Gompertz 生长曲线拟合个体体重记录：

    W(t) = A · exp(−b · exp(−k·t))

A 为成熟体重，b/k 决定生长速率与拐点。曲线可外推预测目标体重所需天数，
用于出栏排期与饲草料预算；样本不足 4 条时退化为线性日增重估算。

拟合结果同时给出 R² 与 RMSE，便于判断预测可信度。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import curve_fit

from src import livestock_store as LS

DEFAULT_TARGET_KG = 45.0   # 出栏目标体重（可按品种调整）


def _gompertz(t, a, b, k):
    return a * np.exp(-b * np.exp(-k * t))


def predict(weights: List[Dict], birth_date: Optional[str] = None,
            target_kg: float = DEFAULT_TARGET_KG) -> Dict:
    """weights: [{"ts","value"}] 升序；birth_date 用于换算日龄。"""
    pts = [(str(w["ts"]), float(w["value"])) for w in weights if w.get("value")]
    if len(pts) < 2:
        return {"ok": False, "message": "体重记录不足 2 条，无法预测"}

    # 时间轴：有出生日期用日龄，否则用首条记录起的天数
    from datetime import datetime
    t = []
    if birth_date:
        try:
            b = datetime.strptime(birth_date[:10], "%Y-%m-%d")
            for ts, _ in pts:
                t.append(max((datetime.strptime(ts[:10], "%Y-%m-%d") - b).days, 1))
        except ValueError:
            birth_date = None
    if not birth_date:
        try:
            t0 = datetime.strptime(pts[0][0][:10], "%Y-%m-%d")
            t = [max((datetime.strptime(ts[:10], "%Y-%m-%d") - t0).days, 0) for ts, _ in pts]
        except ValueError:
            t = list(range(len(pts)))

    x = np.array(t, dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    if not birth_date:
        x = x - x.min()   # 无出生日期时以首条记录为零点

    result = {"ok": True, "current_kg": round(float(y[-1]), 2),
              "points": len(pts), "target_kg": target_kg,
              "age_days": int(x[-1]) if birth_date else None}

    # 样本足够则拟合 Gompertz，否则用线性日增重
    model_ok = False
    if len(pts) >= 4 and x.max() > 3:
        try:
            p0 = [max(y.max() * 1.3, target_kg), 2.0, 0.01]
            popt, _ = curve_fit(_gompertz, x, y, p0=p0, maxfev=20000,
                                bounds=([y.max(), 0.01, 1e-4], [y.max() * 3, 10, 1]))
            pred = _gompertz(x, *popt)
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-9
            r2 = 1 - ss_res / ss_tot
            model_ok = r2 > 0.5 and popt[0] > y.max() * 0.95
            if model_ok:
                a, b_, k = popt
                adg = float((_gompertz(x[-1], a, b_, k) - _gompertz(max(x[-1] - 30, 0), a, b_, k)) / 30)
                result.update({
                    "model": "Gompertz", "r2": round(r2, 3),
                    "mature_weight_kg": round(float(a), 1),
                    "adg_kg": round(adg, 3),
                    "pred_30d_kg": round(float(_gompertz(x[-1] + 30, a, b_, k)), 1),
                    "pred_60d_kg": round(float(_gompertz(x[-1] + 60, a, b_, k)), 1),
                })
                # 解出达到目标体重所需日龄
                if target_kg < a:
                    t_target = -(1 / k) * np.log(-np.log(target_kg / a) / b_)
                    days_left = float(t_target - x[-1])
                    result["days_to_target"] = int(round(days_left)) if days_left > 0 else 0
                    result["age_at_target_days"] = int(round(float(t_target))) if days_left > 0 else int(x[-1])
        except Exception:  # noqa: BLE001 拟合失败退回线性
            model_ok = False

    if not model_ok:
        span = max(x[-1] - x[0], 1)
        adg = float((y[-1] - y[0]) / span)
        result.update({"model": "线性估算", "adg_kg": round(adg, 3),
                       "pred_30d_kg": round(float(y[-1] + adg * 30), 1),
                       "pred_60d_kg": round(float(y[-1] + adg * 60), 1)})
        if adg > 0:
            result["days_to_target"] = int(max(round((target_kg - y[-1]) / adg), 0))
        else:
            result["days_to_target"] = None

    d = result.get("days_to_target")
    result["advice"] = (
        f"按当前增重，约 {d} 天可达 {target_kg} kg 出栏体重，建议提前安排饲草与销售。" if d is not None
        else "增重停滞，建议核查日粮与健康状态。")
    if d is not None:
        from datetime import date, timedelta
        result["target_date"] = (date.today() + timedelta(days=int(d))).isoformat()

    # 图表数据：实测点、拟合曲线、未来 90 天预测
    result["weights"] = [
        {"ts": ts, "age_days": int(day), "value": round(float(val), 2)}
        for (ts, val), day in zip(pts, x)
    ]
    last_age = int(x[-1])
    if model_ok:
        curve = []
        for day in range(int(x.min()), last_age + 91, 7):
            curve.append({"age_days": int(day),
                          "value": round(float(_gompertz(day, a, b_, k)), 2)})
        result["curve"] = curve
        result["forecast"] = [
            {"age_days": last_age + step,
             "value": round(float(_gompertz(last_age + step, a, b_, k)), 2)}
            for step in (30, 60, 90)
        ]
    else:
        adg = result.get("adg_kg") or 0
        result["forecast"] = [
            {"age_days": last_age + step,
             "value": round(float(y[-1] + adg * step), 2)}
            for step in (30, 60, 90)
        ]
    return result


def assess(animal_id: str, target_kg: float = DEFAULT_TARGET_KG) -> Dict:
    animal = LS.get_animal(animal_id) or {}
    weights = LS.series(animal_id, "weight", limit=60)
    if not weights:
        return {"ok": False, "message": f"个体 {animal_id} 无体重记录"}
    res = predict(weights, animal.get("birth_date"), target_kg)
    res["animal_id"] = animal_id
    res["animal"] = animal
    res["last_weight_ts"] = weights[-1]["ts"]
    return res


def herd(target_kg: float = DEFAULT_TARGET_KG) -> Dict:
    """群体生长概览：与生产链档案、观测同一数据源。"""
    rows = []
    for a in LS.list_animals(limit=500):
        aid = a["animal_id"]
        ws = LS.series(aid, "weight", limit=60)
        row = {"animal_id": aid, "ear_tag": a.get("ear_tag"), "breed": a.get("breed"),
               "age_days": LS.age_days(a), "current_kg": None, "adg_kg": None,
               "pred_60d_kg": None, "days_to_target": None, "model": None,
               "r2": None, "last_weight_ts": None, "points": len(ws)}
        if ws:
            row["current_kg"] = round(float(ws[-1]["value"]), 1)
            row["last_weight_ts"] = ws[-1]["ts"]
            if len(ws) >= 2:
                r = predict(ws, a.get("birth_date"), target_kg)
                if r.get("ok"):
                    row.update({"adg_kg": r.get("adg_kg"),
                                "pred_60d_kg": r.get("pred_60d_kg"),
                                "days_to_target": r.get("days_to_target"),
                                "model": r.get("model"), "r2": r.get("r2")})
        rows.append(row)

    recorded = [r for r in rows if r["current_kg"] is not None]
    adgs = [r["adg_kg"] for r in recorded if r["adg_kg"] is not None]
    summary = {
        "total": len(rows),
        "recorded": len(recorded),
        "avg_current_kg": round(sum(r["current_kg"] for r in recorded) / len(recorded), 1) if recorded else None,
        "avg_adg_kg": round(sum(adgs) / len(adgs), 3) if adgs else None,
        "near_market": sum(1 for r in recorded if r["days_to_target"] is not None and r["days_to_target"] <= 30),
        "slow_growth": sum(1 for r in recorded if r["adg_kg"] is not None and r["adg_kg"] < 0.08),
        "target_kg": target_kg,
    }
    rows.sort(key=lambda x: (x["days_to_target"] is None, x["days_to_target"] or 0))
    return {"ok": True, "summary": summary, "items": rows}
