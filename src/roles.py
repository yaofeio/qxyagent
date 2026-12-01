# -*- coding: utf-8 -*-
"""角色系统：三种角色 + 模块可见性 + 技能侧重

唯一真源。agent.py 通过 `from src.roles import *` 复用这里的常量。
"""

# 三种角色：管理人员（数据驱动决策）/ 科研人员（模型算法+阈值）/ 牧民（一线生产操作）
# 每个角色有不同的模块可见性（roles[role_id]["modules"]）和技能侧重
ROLES = {
    "manager": {
        "id": "manager",
        "name": "管理人员",
        "emoji": "📊",
        "tagline": "数据驱动决策，全链路经营视图",
        "description": "关注营销数据舱、数据全链路展示、全产业链经营；调用前端设计与数据分析能力生成汇报看板。",
        "modules": {
            "agent", "skills", "qa",
            "alerts", "production", "resource", "agentops", "profile",
        },
        "focus_modules": {
            "resource": "营销数据舱 / 销售台账 / 市场行情 / 生长预测 / 草场载畜",
            "production": "档案全链路 · 销售与溯源联动 · 饲喂与健康指标看板",
            "alerts": "告警统计 · 趋势 · 处置时长 · 四色分布",
        },
        "recommended_skills": [
            "weather_alert", "alert_center", "growth_forecast",
            "pasture_carrying", "traceability", "marketing_overview",
        ],
        "welcome": "您好，我是祁小羊。已为您切换到【管理人员】视角，数据舱、全链路经营视图随时调用。您想先看哪块数据？",
    },
    "researcher": {
        "id": "researcher",
        "name": "科研人员",
        "emoji": "🔬",
        "tagline": "阈值分析 · 模型算法 · 性能测定",
        "description": "重点关注羊只性能测定、育种指数、体尺关键点、阈值分析与模型算法；调用开发工具和数据分析进行研究实验。",
        "modules": {
            "agent", "skills", "qa",
            "profile", "production", "alerts",
        },
        "focus_modules": {
            "profile": "育种指数 · 体尺关键点 · 产奶分析 · 品种识别 · A/B 实验",
            "production": "健康预警阈值校准 · 发情概率算法对比",
            "alerts": "冷热应激 THI/WCT 阈值 · 寒潮/暴雪分级算法",
        },
        "recommended_skills": [
            "breeding_index", "body_keypoints", "milk_analysis",
            "behavior_analysis", "weather_alert", "health_alert",
        ],
        "welcome": "您好，我是祁小羊。已为您切换到【科研人员】视角，育种指数、体尺关键点、产奶分析、品种识别与算法实验均可直接调用。您想跑哪个指标？",
    },
    "herder": {
        "id": "herder",
        "name": "牧民",
        "emoji": "🐑",
        "tagline": "一线生产 · 天气 → 饲喂 → 出栏全链条",
        "description": "重点关注气象预警、草场载畜、生产链档案、饲喂方案、疫苗记录、销售与溯源；界面简洁，一键直达最常用操作。",
        "modules": {
            "agent", "qa",
            "alerts", "production", "resource",
        },
        "focus_modules": {
            "alerts": "寒潮/暴雪/大风 · 冷/热应激 · 火险 · 处置建议",
            "production": "档案录入 · 健康预警 · 饲喂方案 · 发情配种",
            "resource": "草场载畜 · 生长预测 · 销售台账 · 全程溯源",
        },
        "recommended_skills": [
            "weather_alert", "alert_center", "feeding_plan",
            "estrus_repro", "health_alert", "traceability",
        ],
        "welcome": "您好，我是祁小羊。已为您切换到【牧民】视角，天气、草场、饲喂、防疫、销售、溯源全链条数据随时看。今天想先查天气还是看羊群健康？",
    },
}

DEFAULT_ROLE = "manager"  # 新用户默认管理人员


def public_roles():
    """返回所有角色元信息（含 modules 集合给前端过滤卡片用，不含 sensitive 字段）"""
    return {
        rid: {
            "id": r["id"], "name": r["name"], "emoji": r["emoji"],
            "tagline": r["tagline"], "description": r["description"],
            "focus_modules": r["focus_modules"],
            "recommended_skills": r["recommended_skills"],
            "modules": sorted(r["modules"]),
        }
        for rid, r in ROLES.items()
    }
