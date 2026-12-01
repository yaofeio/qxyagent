# -*- coding: utf-8 -*-
"""草场载畜与轮牧测算
=========================================================

载畜量（羊单位）
----------------
    理论载畜量 = 草场面积 × 单位产草量 × 利用率 ÷ 单羊单位年需草量

- 单位产草量：kg 干物质 / hm²·年（可由样方实测或遥感 NDVI 反演后填入）
- 利用率：一般 50%（留足再生与越冬，荒漠草原取 40%）
- 单羊单位年需草量：默认 450 kg 干物质（1 羊单位 = 50 kg 成年羊）

存栏折算
--------
    羊单位 = (体重 / 50) ^ 0.75

超载率 = (实际存栏 − 理论载畜量) / 理论载畜量

轮牧
----
    小区数 ≈ (放牧季天数 + 每小区休牧天数) / 每小区放牧天数
"""
from __future__ import annotations

from typing import Dict


def carrying_capacity(area_ha: float, yield_kg_dm_per_ha: float,
                      utilization: float = 0.5, need_per_su_kg: float = 450.0,
                      avg_weight_kg: float = 45.0, heads: int = 0,
                      graze_days: int = 150, graze_per_paddock: int = 7,
                      rest_days: int = 30) -> Dict:
    """计算理论载畜量、超载情况与轮牧方案。"""
    area = max(float(area_ha), 0.01)
    yield_ = max(float(yield_kg_dm_per_ha), 1.0)
    util = min(max(float(utilization), 0.1), 0.9)

    total_dm = area * yield_ * util                      # kg DM/年 可采食
    capacity = total_dm / max(need_per_su_kg, 1.0)       # 羊单位

    su_per_head = (max(float(avg_weight_kg), 1.0) / 50.0) ** 0.75
    stock_su = su_per_head * max(int(heads), 0)
    required_dm = stock_su * max(need_per_su_kg, 1.0)
    capacity_heads = int(round(capacity / su_per_head)) if su_per_head > 0 else 0
    gap_heads = capacity_heads - max(int(heads), 0)
    gap_dm = total_dm - required_dm

    over = (stock_su - capacity) / capacity if capacity > 0 else 0.0
    if over > 0.2:
        status, advice = "严重超载", f"立即压减约 {abs(round(gap_heads))} 只或增加放牧面积，优先出栏老弱个体；补充舍饲饲草。"
    elif over > 0:
        status, advice = "轻度超载", f"建议压减约 {abs(round(gap_heads))} 只，控制放牧强度；适当延长休牧并监测植被盖度。"
    elif over > -0.15:
        status, advice = "接近平衡", "维持当前载畜量，按计划轮牧即可。"
    else:
        status, advice = "有载畜余量", f"理论上可增加约 {round(gap_heads)} 只，但需保留 20% 安全余量应对灾年。"

    total_cycle = max(int(graze_per_paddock) + int(rest_days), 1)
    paddocks = max(round((int(graze_days) + int(rest_days)) / total_cycle), 2)
    return {
        "ok": True,
        "area_ha": round(area, 2),
        "available_dm_kg": round(total_dm, 0),
        "required_dm_kg": round(required_dm, 0),
        "gap_dm_kg": round(gap_dm, 0),
        "hay_equiv_kg": round(max(gap_dm, 0) / 0.85, 0),
        "capacity_su": round(capacity, 1),
        "capacity_heads": int(round(capacity_heads)),
        "stock_su": round(stock_su, 1),
        "heads": int(heads),
        "gap_heads": int(round(gap_heads)),
        "per_ha_capacity_su": round(capacity / area, 2),
        "su_per_head": round(su_per_head, 2),
        "overload_ratio": round(over, 3),
        "status": status,
        "advice": advice,
        "rotation": {
            "paddocks": int(paddocks),
            "area_per_paddock_ha": round(area / paddocks, 2),
            "graze_days": int(graze_days),
            "graze_per_paddock_days": int(graze_per_paddock),
            "rest_days": int(rest_days),
        },
        "note": "产草量建议用样方实测（每年 8 月）或遥感 NDVI 反演，利用率按草原类型调整。",
    }
