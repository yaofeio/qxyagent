# -*- coding: utf-8 -*-
"""饲喂方案
=========================================================

按其体重、日增重与生理阶段计算能量与蛋白需要量，再以线性规划求**最低成本日粮**。

需要量（肉羊常用简化式，可按当地饲养标准校准）
--------------------------------------------
维持代谢能  MEm = 0.45 × BW^0.75          (MJ/d)
增重代谢能  MEg = ADG × 32                (MJ/d，每 kg 增重约 32 MJ)
阶段系数    生长期 1.0 / 妊娠后期 1.5 / 泌乳期 1.3 + 0.4×(羔数−1)
维持粗蛋白  CPm = 4.0 × BW^0.75           (g/d)
增重粗蛋白  CPg = ADG × 180               (g/d)
干物质采食  DMI = 3.2% × BW               (kg DM/d)

约束：能量达标、蛋白达标、干物质不超上限且不少于 85%（避免"配方过稀"）、
粗饲料干物质占比 ≥40%、各原料用量设上下限；目标函数为日粮成本最小。

原料营养值采用常见参考值，价格可在 FEEDS 中按当地行情修改。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linprog

# 每 kg 鲜重的营养含量与价格（价格单位：元/kg 鲜重，示例价，可现场维护）
FEEDS: Dict[str, Dict] = {
    "青干草":   {"dm": 0.88, "me": 7.5,  "cp": 0.080, "cost": 1.40, "rough": True,  "max": 1.6},
    "苜蓿干草": {"dm": 0.90, "me": 9.0,  "cp": 0.170, "cost": 2.20, "rough": True,  "max": 1.2},
    "燕麦草":   {"dm": 0.90, "me": 8.0,  "cp": 0.090, "cost": 1.60, "rough": True,  "max": 1.2},
    "玉米青贮": {"dm": 0.30, "me": 9.5,  "cp": 0.070, "cost": 0.60, "rough": True,  "max": 2.5},
    "玉米":     {"dm": 0.86, "me": 13.5, "cp": 0.085, "cost": 2.80, "rough": False, "max": 0.6},
    "豆粕":     {"dm": 0.89, "me": 12.0, "cp": 0.430, "cost": 3.90, "rough": False, "max": 0.35},
    "麸皮":     {"dm": 0.88, "me": 10.0, "cp": 0.150, "cost": 2.00, "rough": False, "max": 0.4},
    "菜籽粕":   {"dm": 0.90, "me": 10.5, "cp": 0.360, "cost": 2.90, "rough": False, "max": 0.3},
}

STAGE_FACTOR = {"growing": 1.0, "maintenance": 1.0, "gestating_late": 1.5,
                "lactating": 1.3}


def requirements(weight_kg: float, adg_kg: float = 0.15,
                 stage: str = "growing", lambs: int = 1) -> Dict:
    """计算每日能量、蛋白与干物质需要量。"""
    w = max(float(weight_kg), 1.0)
    adg = max(float(adg_kg), 0.0)
    factor = STAGE_FACTOR.get(stage, 1.0)
    if stage == "lactating":
        factor = 1.3 + 0.4 * max(lambs - 1, 0)

    me = (0.45 * w ** 0.75 + adg * 32.0) * factor
    cp = (4.0 * w ** 0.75 + adg * 180.0) * factor
    dmi = 0.032 * w
    return {"weight_kg": w, "adg_kg": adg, "stage": stage,
            "me_mj": round(me, 2), "cp_g": round(cp, 1),
            "dmi_kg": round(dmi, 2)}


def formulate(weight_kg: float, adg_kg: float = 0.15, stage: str = "growing",
              lambs: int = 1, feeds: Optional[Dict] = None) -> Dict:
    """线性规划求解最低成本日粮。"""
    req = requirements(weight_kg, adg_kg, stage, lambs)
    lib = feeds or FEEDS
    names = list(lib.keys())
    n = len(names)

    dm = np.array([lib[f]["dm"] for f in names])
    me = np.array([lib[f]["me"] for f in names]) * dm
    cp = np.array([lib[f]["cp"] for f in names]) * dm * 1000.0   # g/kg 鲜重
    cost = np.array([lib[f]["cost"] for f in names])
    rough = np.array([1.0 if lib[f].get("rough") else 0.0 for f in names])

    A_ub, b_ub = [], []
    # 能量下限、蛋白下限（乘 -1 转 ≤）
    A_ub.append(-me); b_ub.append(-req["me_mj"])
    A_ub.append(-cp); b_ub.append(-req["cp_g"])
    # 干物质上限 / 下限（不低于 85% 采食潜力，避免配方过稀）
    A_ub.append(dm); b_ub.append(req["dmi_kg"])
    A_ub.append(-dm); b_ub.append(-0.85 * req["dmi_kg"])
    # 粗饲料干物质占比 40%~70%，精饲料 ≥30%（保证纤维与能量浓度平衡）
    A_ub.append(0.4 * dm - rough * dm); b_ub.append(0.0)
    A_ub.append(rough * dm - 0.7 * dm); b_ub.append(0.0)
    A_ub.append(0.3 * dm - (1 - rough) * dm); b_ub.append(0.0)

    bounds = [(0, lib[f].get("max", 1.0)) for f in names]
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=bounds, method="highs")
    if not res.success:
        return {"ok": False, "message": "无可行配方，请检查原料库存或放宽约束",
                "requirements": req}

    x = np.round(res.x, 3)
    ration = []
    for i, f in enumerate(names):
        if x[i] <= 0:
            continue
        ration.append({
            "feed": f, "kg_fresh": float(x[i]),
            "kg_dm": round(float(x[i] * dm[i]), 3),
            "me_mj": round(float(x[i] * me[i]), 2),
            "cp_g": round(float(x[i] * cp[i]), 1),
            "cost": round(float(x[i] * cost[i]), 2),
            "type": "粗饲料" if rough[i] else "精饲料",
        })

    tot = {"kg_fresh": round(float(x.sum()), 2),
           "kg_dm": round(float((x * dm).sum()), 2),
           "me_mj": round(float((x * me).sum()), 2),
           "cp_g": round(float((x * cp).sum()), 1),
           "cost": round(float((x * cost).sum()), 2)}
    return {
        "ok": True, "requirements": req, "ration": ration, "total": tot,
        "me_ratio": round(tot["me_mj"] / req["me_mj"], 3),
        "cp_ratio": round(tot["cp_g"] / req["cp_g"], 3),
        "rough_share": round(float((x * dm * rough).sum() / max((x * dm).sum(), 1e-9)), 3),
        "cost_30d": round(tot["cost"] * 30, 2),
        "note": "能量/蛋白比 ≥1.0 表示满足需要；粗饲料占比建议 40%~70%",
    }
