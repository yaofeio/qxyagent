# -*- coding: utf-8 -*-
"""
祁小羊 · 智能体 —— 智能体内核
=========================================================
面向青海省祁连藏羊智慧养殖的领域智能体，按智能体建设标准实现八层能力：

  1. 角色层（Persona）      角色设定、目标、风格、能力边界
  2. 感知层（Perception）   文本输入解析、槽位抽取、多轮上下文
  3. 认知层（Cognition）    意图识别、领域判定、可选大模型推理
  4. 规划层（Planning）     任务拆解为可执行步骤
  5. 执行层（Action）       技能注册表 + 工具调用（复用平台9大模块能力）
  6. 记忆层（Memory）       会话短期记忆 + 长期事实记忆（JSON落盘）
  7. 反思层（Reflection）   结果校验、置信度评估、数据来源标注
  8. 安全与可观测层         安全护栏、全链路Trace日志

技术支持：甘肃农业大学信息科学技术学院
"""
import json
import re
import threading
import time
import uuid
from datetime import datetime

import config as C

_START_TS = time.time()
_MEM_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}

MEMORY_PATH = C.DATA_DIR / "agent_memory.json"
TRACE_PATH = C.LOG_DIR / "agent_trace.jsonl"
MAX_SESSION_MESSAGES = 40      # 单会话保留最近 40 条对话
MAX_FACTS = 100                # 长期事实记忆上限
MAX_SESSIONS = 100             # 记忆文件最多保留 100 个会话
MAX_TRACE_BYTES = 2 * 1024 * 1024   # 轨迹文件超过 2MB 自动裁剪
MAX_TRACE_LINES = 1000              # 裁剪后保留最近 1000 条

# ======================== 角色层：人设与边界 ========================
PERSONA = {
    "name": C.AGENT_NAME,
    "full_name": C.AGENT_FULL_NAME,
    "version": C.AGENT_VERSION,
    "role": "祁连藏羊智慧养殖智能体",
    "tagline": C.AGENT_TAGLINE,
    "motto": C.AGENT_MOTTO,
    "goal": "用数据与模型能力帮助养殖户完成品种识别、育种选留、体尺评估、"
            "行为监测、产奶分析、数据采集与算法验证，并给出可执行建议。",
    "style": "简洁、专业、先结论后步骤；主动追问缺失参数；结论标注数据来源。",
    "scope": "青海省祁连藏羊及高原羊养殖相关的品种、育种、体尺、行为、产奶、"
             "饲喂、繁殖、疾病防控、数据采集与模型实验。",
    "constraints": [
        "疾病以兽医现场诊断为准，用药须遵医嘱",
        "不提供人用药物、投毒等有害内容",
    ],
}

# ======================== 建设标准映射 ========================
AGENT_STANDARDS = [
    {"key": "角色设定", "layer": "Persona",
     "desc": "明确身份、目标、服务对象、话术风格与能力边界",
     "impl": "PERSONA 常量 + DeepSeek 系统提示词"},
    {"key": "感知与理解", "layer": "Perception",
     "desc": "解析自然语言，抽取业务参数，支持多轮补全",
     "impl": "extract_slots() 槽位抽取 + 会话 pending 状态"},
    {"key": "意图识别", "layer": "Cognition",
     "desc": "判断用户想调用的技能，区分业务问题与闲聊",
     "impl": "detect_intents() 关键词加权打分"},
    {"key": "任务规划", "layer": "Planning",
     "desc": "把目标拆解为「理解→校验→调用→生成→复核」步骤",
     "impl": "build_plan() 输出可展示的步骤链"},
    {"key": "工具调用", "layer": "Action",
     "desc": "技能注册表统一描述入参、出参与数据来源，按需执行",
     "impl": "SKILLS 注册表 + execute_skill()"},
    {"key": "记忆机制", "layer": "Memory",
     "desc": "会话上下文短期记忆 + 跨会话长期事实记忆",
     "impl": "data/agent_memory.json 双级记忆"},
    {"key": "反思校验", "layer": "Reflection",
     "desc": "执行后复核参数完整性、结果可用性与来源标注",
     "impl": "reflect() 生成置信度与提示"},
    {"key": "安全护栏", "layer": "Guardrails",
     "desc": "领域边界、医疗免责声明、有害内容拒答",
     "impl": "check_guardrails()"},
    {"key": "可观测性", "layer": "Observability",
     "desc": "每次运行记录意图、计划、工具调用、耗时，可追溯",
     "impl": "logs/agent_trace.jsonl + /api/agent/trace"},
]

# ======================== 技能注册表 ========================
SKILLS = [
    {
        "id": "breeding_index", "name": "育种指数评估", "category": "核心业务",
        "description": "根据日增重与体尺计算育种指数，给出选留等级建议",
        "module_id": "breeding", "module_title": "羊只性能测定",
        "keywords": ["育种", "育种指数", "种羊", "选留", "遗传", "选种"],
        "strong_keywords": ["育种指数", "育种分析", "日增重", "体长", "胸围", "体高"],
        "params": [
            {"key": "daily_gain", "label": "日增重", "unit": "g/天", "required": True},
            {"key": "keypoints", "label": "体尺（至少3项）", "unit": "cm", "required": True},
        ],
        "source": "育种模型（models/breeding_v2_resnet.keras）",
    },
    {
        "id": "milk_analysis", "name": "产奶分析", "category": "核心业务",
        "description": "FPCM 标准乳折算 + 文献参考区间评分 + 饲喂建议",
        "module_id": "milk", "module_title": "羊只性能测定",
        "keywords": ["产奶", "奶量", "乳脂", "乳蛋白", "泌乳"],
        "strong_keywords": ["产奶分析", "产奶量", "乳脂率", "乳蛋白率", "FCM", "标准乳", "FPCM"],
        "params": [
            {"key": "milk_yield", "label": "日产量", "unit": "kg", "required": True},
            {"key": "fat", "label": "乳脂率", "unit": "%", "required": True},
            {"key": "protein", "label": "乳蛋白率", "unit": "%", "required": True},
        ],
        "source": "产奶分析模型（FPCM/FCM4 标准乳 + 参考区间评分 + 泌乳曲线）",
    },
    {
        "id": "weather_alert", "name": "气象预警", "category": "环境监测",
        "description": "墨迹天气实时数据与自建气象站双通道，按国标四色信号评估寒潮/暴雪/大风/冷热应激/火险并落库",
        "module_id": "alerts", "module_title": "气象预警与告警中心",
        "keywords": ["天气", "气象", "预警", "寒潮", "暴雪", "大风", "冷应激", "热应激",
                     "降温", "雪灾", "火险", "THI"],
        "strong_keywords": ["气象预警", "天气预警", "寒潮预警", "暴雪预警", "查天气", "牧场天气"],
        "params": [
            {"key": "lat", "label": "纬度", "unit": "°", "required": False},
            {"key": "lon", "label": "经度", "unit": "°", "required": False},
            {"key": "stage", "label": "羊群阶段", "unit": "adult/lamb", "required": False},
        ],
        "source": "气象预警引擎（墨迹天气实时数据 + 牧场风险规则）",
    },
    {
        "id": "alert_center", "name": "告警查询", "category": "环境监测",
        "description": "查询当前未处理告警与统计，按等级排序",
        "module_id": "alerts", "module_title": "气象预警与告警中心",
        "keywords": ["告警", "报警", "预警列表", "待处理", "风险提醒"],
        "strong_keywords": ["查看告警", "当前告警", "告警列表", "有没有预警", "待处理告警"],
        "params": [],
        "source": "告警中心（SQLite 记录 + 冷却去重）",
    },
    {
        "id": "health_alert", "name": "健康预警", "category": "生产链",
        "description": "按体温/活动量/采食/体况偏离基线评估个体健康风险并给出处置建议",
        "module_id": "production", "module_title": "生产链管理",
        "keywords": ["健康", "生病", "发烧", "不吃", "采食下降", "活动量低", "体况下降", "疾病"],
        "strong_keywords": ["健康预警", "是否生病", "健康评估", "异常检测"],
        "params": [{"key": "animal_id", "label": "个体编号", "unit": "", "required": True}],
        "source": "健康预警规则引擎（个体基线偏离 + 组合规则）",
    },
    {
        "id": "feeding_plan", "name": "饲喂方案", "category": "生产链",
        "description": "按体重与阶段计算能量蛋白需要量，线性规划求最低成本日粮",
        "module_id": "production", "module_title": "生产链管理",
        "keywords": ["饲喂", "日粮", "配方", "精料", "粗饲料", "补饲", "草料"],
        "strong_keywords": ["饲喂方案", "日粮配方", "怎么喂", "配比"],
        "params": [
            {"key": "weight_kg", "label": "体重", "unit": "kg", "required": True},
            {"key": "adg_kg", "label": "日增重", "unit": "kg", "required": False},
        ],
        "source": "饲喂配方模型（NRC/AFRC 简化需要量 + 线性规划）",
    },
    {
        "id": "estrus_repro", "name": "发情配种", "category": "生产链",
        "description": "由活动量突增识别发情，输出概率、配种窗口与复配建议",
        "module_id": "production", "module_title": "生产链管理",
        "keywords": ["发情", "配种", "繁殖", "试情", "情期"],
        "strong_keywords": ["发情鉴定", "什么时候配种", "配种窗口"],
        "params": [{"key": "animal_id", "label": "个体编号", "unit": "", "required": True}],
        "source": "发情鉴定模型（活动量基线偏离）",
    },
    {
        "id": "growth_forecast", "name": "生长预测", "category": "资源与经营",
        "description": "Gompertz 曲线拟合体重，预测增重与出栏天数",
        "module_id": "resource", "module_title": "资源与经营",
        "keywords": ["生长", "增重", "出栏", "体重预测", "日增重"],
        "strong_keywords": ["生长预测", "什么时候出栏", "增重曲线"],
        "params": [{"key": "animal_id", "label": "个体编号", "unit": "", "required": True}],
        "source": "生长模型（Gompertz 曲线）",
    },
    {
        "id": "pasture_carrying", "name": "草场载畜", "category": "资源与经营",
        "description": "按草场面积与产草量核算载畜量、超载率与轮牧小区",
        "module_id": "resource", "module_title": "资源与经营",
        "keywords": ["草场", "载畜", "轮牧", "超载", "放牧", "草畜平衡", "产草量"],
        "strong_keywords": ["草场载畜", "载畜量计算", "能养多少羊"],
        "params": [
            {"key": "area_ha", "label": "草场面积", "unit": "公顷", "required": True},
            {"key": "yield_kg_dm_per_ha", "label": "单位产草量", "unit": "kg DM/hm²", "required": True},
        ],
        "source": "草畜平衡模型（可采食量 ÷ 单羊年需草量）",
    },
    {
        "id": "traceability", "name": "个体溯源", "category": "资源与经营",
        "description": "汇总个体档案、观测与生产事件，生成溯源码与生命周期时间线",
        "module_id": "resource", "module_title": "资源与经营",
        "keywords": ["溯源", "追溯", "档案", "耳标", "生命周期"],
        "strong_keywords": ["溯源档案", "查档案", "追溯信息"],
        "params": [{"key": "animal_id", "label": "个体编号", "unit": "", "required": True}],
        "source": "溯源档案（档案 + 观测 + 事件聚合，SHA1 溯源码）",
    },
    {
        "id": "body_estimate", "name": "体尺参数估计", "category": "核心业务",
        "description": "根据日增重与胎次预测10项体尺",
        "module_id": "breeding", "module_title": "羊只性能测定",
        "keywords": ["体尺", "体尺预测", "体尺估计", "胎次"],
        "strong_keywords": ["体尺估计", "体尺预测", "预测体尺", "胎次"],
        "params": [
            {"key": "daily_gain", "label": "日增重", "unit": "g/天", "required": True},
            {"key": "parity", "label": "胎次", "unit": "胎", "required": False},
        ],
        "source": "体尺回归模型（models/body_v2.keras）",
    },
    {
        "id": "breed_identify", "name": "品种识别", "category": "视觉感知",
        "description": "上传羊只照片识别品种（需在对应模块上传图片）",
        "module_id": "breed", "module_title": "羊只性能测定",
        "keywords": ["品种", "品种识别", "什么品种", "识别"],
        "strong_keywords": ["品种识别", "什么品种", "识别品种", "羊只照片"],
        "params": [],
        "source": "品种识别 MobileNetV2 v3（models/breed_cnn_v3.keras）",
    },
    {
        "id": "behavior_analysis", "name": "行为分析", "category": "视觉感知",
        "description": "分析采食、反刍、站立、卧息、行走五类行为（需上传图片/视频）",
        "module_id": "behavior", "module_title": "羊只性能测定",
        "keywords": ["行为", "行为分析", "采食", "反刍", "卧息", "行走"],
        "strong_keywords": ["行为分析", "采食行为", "反刍行为", "卧息", "行走"],
        "params": [],
        "source": "行为识别模型（models/behavior_v2.keras）",
    },
    {
        "id": "multiview", "name": "多视角点云获取", "category": "数据采集",
        "description": "多视角图片上传、点云处理与三维体尺重建",
        "module_id": "multiview", "module_title": "羊只性能测定",
        "keywords": ["多视角", "点云", "三维", "重建"],
        "strong_keywords": ["多视角", "点云", "三维重建", "点云处理"],
        "params": [],
        "source": "点云处理管线（配准/背景移除/DBSCAN/体尺估计）",
    },
    {
        "id": "experiment_compare", "name": "算法改进对比", "category": "模型评估",
        "description": "运行或查看5个基线模型与3个改进模型的A/B对比实验",
        "module_id": "experiment", "module_title": "羊只性能测定",
        "keywords": ["实验", "对比", "A/B", "改进"],
        "strong_keywords": ["算法对比", "改进对比", "实验报告", "模型对比", "A/B"],
        "params": [],
        "source": "results/experiment_report.json",
    },
    {
        "id": "data_collect", "name": "实测数据采集", "category": "数据采集",
        "description": "录入或批量导入实测数据，下载采集模板",
        "module_id": "collect", "module_title": "羊只性能测定",
        "keywords": ["采集", "录入", "实测", "导入", "模板"],
        "strong_keywords": ["数据采集", "实测记录", "录入数据", "采集模板", "批量导入"],
        "params": [],
        "source": "data/raw/real_collect/real_breeding_records.csv",
    },
    {
        "id": "knowledge_qa", "name": "全领域知识问答", "category": "认知",
        "description": "回答祁连藏羊养殖、饲喂、繁殖、疾病防控等专业问题",
        "module_id": "qa", "module_title": "全领域知识问答",
        "keywords": ["怎么", "如何", "为什么", "怎么办", "防治", "症状", "建议"],
        "strong_keywords": ["羔羊", "母羊", "羊痘", "口蹄疫", "补饲", "防疫", "接羔",
                            "断奶", "育肥", "驱虫", "饲料", "繁殖", "疾病", "治疗"],
        "params": [],
        "source": "DeepSeek 大模型 / 本地祁连藏羊知识库",
    },
    {
        "id": "agent_status", "name": "智能体自检", "category": "系统",
        "description": "介绍自身能力、查看运行状态与技能清单",
        "module_id": "agent", "module_title": "祁小羊 · 智能体",
        "keywords": ["你是谁", "介绍", "能力", "你能做什么", "状态", "自我介绍"],
        "strong_keywords": ["你是谁", "介绍自己", "介绍一下你自己", "自我介绍",
                            "你能做什么", "你能干什么", "你的能力", "智能体状态"],
        "params": [],
        "source": "智能体内核运行状态",
    },
    {
        "id": "memory_write", "name": "长期记忆写入", "category": "系统",
        "description": "把用户偏好或关键事实写入长期记忆",
        "module_id": "agentops", "module_title": "智能体监控",
        "keywords": ["记住", "帮我记", "记一下"],
        "strong_keywords": ["记住", "帮我记", "记下来", "别忘了"],
        "params": [],
        "source": "data/agent_memory.json",
    },
    {
        "id": "memory_read", "name": "长期记忆读取", "category": "系统",
        "description": "查看已保存的长期记忆事实",
        "module_id": "agentops", "module_title": "智能体监控",
        "keywords": ["记得", "记忆", "之前说过"],
        "strong_keywords": ["你还记得", "我的记忆", "记忆库", "之前说过", "记住了什么"],
        "params": [],
        "source": "data/agent_memory.json",
    },
]
SKILL_MAP = {s["id"]: s for s in SKILLS}

MODULE_TITLES = {
    "agent": "祁小羊 · 智能体",
    "qa": "全领域知识问答",
    "breed": "羊只性能测定",
    # 以下 5 个已合并为「羊只性能测定」的各页签，标题统一
    "breeding": "羊只性能测定",
    "multiview": "羊只性能测定",
    "behavior": "羊只性能测定",
    "milk": "羊只性能测定",
    "collect": "羊只性能测定",
    "experiment": "羊只性能测定",
    "settings": "智能体监控",
    "skills": "智能体技能库",
    "agentops": "智能体监控",
    "alerts": "气象预警与告警中心",
    "production": "生产链管理",
    "resource": "资源与经营",
    "profile": "羊只性能测定",
}


# ======================== 角色系统 ========================
# 角色定义已抽取到 src/roles.py，这里统一导入
from src.roles import ROLES, DEFAULT_ROLE, public_roles  # noqa: E402
from src.custom_skills import *  # noqa: E402,F401  # 自定义技能 CRUD + merge_skills_for_role

# 向后兼容：原来 all_roles() 返回不含敏感字段的元信息
def all_roles():  # noqa: F811
    return public_roles()


def get_role():
    """获取当前角色（从内存文件读取，缺省 DEFAULT_ROLE）"""
    mem = _load_memory()
    rid = mem.get("role")
    if rid in ROLES:
        return ROLES[rid]
    return ROLES[DEFAULT_ROLE]


def set_role(role_id):
    """设置当前角色，写入内存文件"""
    if role_id not in ROLES:
        return None
    mem = _load_memory()
    mem["role"] = role_id
    _save_memory(mem)
    return ROLES[role_id]


KEYPOINT_NAMES = list(C.KEYPOINT_NAMES)

# 体尺典型中位数（用于未提供项兜底，避免统一用 70cm 造成的分布外外推）
DEFAULT_KEYPOINTS = {
    "体高": 71.0, "体长": 82.0, "胸深": 34.0, "胸围": 96.0, "十字部高": 69.0,
    "胸宽": 27.0, "腰宽": 24.0, "臀宽": 26.0, "管围": 8.5, "背宽": 22.0,
}

# ======================== 记忆层 ========================
def _empty_memory():
    return {"sessions": {}, "facts": []}


def _load_memory():
    if not MEMORY_PATH.exists():
        return _empty_memory()
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return _empty_memory()
        data.setdefault("sessions", {})
        data.setdefault("facts", [])
        return data
    except (json.JSONDecodeError, OSError):
        return _empty_memory()


def _save_memory(mem):
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    sessions = mem.get("sessions") or {}
    if len(sessions) > MAX_SESSIONS:
        keep = sorted(sessions.items(),
                      key=lambda kv: kv[1].get("updated_at", ""), reverse=True)
        mem["sessions"] = dict(keep[:MAX_SESSIONS])
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_session(session_id):
    with _MEM_LOCK:
        mem = _load_memory()
        sess = mem["sessions"].get(session_id)
        if not sess:
            sess = {"messages": [], "pending": None, "created_at": _now()}
            mem["sessions"][session_id] = sess
            _save_memory(mem)
        return json.loads(json.dumps(sess, ensure_ascii=False))


def _append_message(session_id, role, content):
    with _MEM_LOCK:
        mem = _load_memory()
        sess = mem["sessions"].setdefault(
            session_id, {"messages": [], "pending": None, "created_at": _now()})
        sess["messages"].append({"role": role, "content": content, "ts": _now()})
        sess["messages"] = sess["messages"][-MAX_SESSION_MESSAGES:]
        sess["updated_at"] = _now()
        _save_memory(mem)


def _set_pending(session_id, pending):
    with _MEM_LOCK:
        mem = _load_memory()
        sess = mem["sessions"].setdefault(
            session_id, {"messages": [], "pending": None, "created_at": _now()})
        sess["pending"] = pending
        sess["updated_at"] = _now()
        _save_memory(mem)


def _set_context(session_id, skill_id, slots):
    """记录最近一次成功执行的技能与参数，供追问与增补参数使用"""
    with _MEM_LOCK:
        mem = _load_memory()
        sess = mem["sessions"].setdefault(
            session_id, {"messages": [], "pending": None, "created_at": _now()})
        sess["context"] = {"skill_id": skill_id, "slots": dict(slots or {}),
                           "updated_at": _now()}
        sess["updated_at"] = _now()
        _save_memory(mem)


def get_context(session_id):
    """读取最近一次执行的技能上下文"""
    with _MEM_LOCK:
        mem = _load_memory()
        sess = mem["sessions"].get(session_id) or {}
        return json.loads(json.dumps(sess.get("context") or {}, ensure_ascii=False))


def add_fact(text):
    """写入长期记忆事实"""
    text = (text or "").strip()
    if not text:
        return False
    with _MEM_LOCK:
        mem = _load_memory()
        if any(f.get("text") == text for f in mem["facts"]):
            return False
        mem["facts"].append({"text": text, "created_at": _now()})
        mem["facts"] = mem["facts"][-MAX_FACTS:]
        _save_memory(mem)
    return True


def list_facts(limit=MAX_FACTS):
    with _MEM_LOCK:
        mem = _load_memory()
        return list(reversed(mem["facts"]))[:limit]


def memory_overview(session_id=None):
    with _MEM_LOCK:
        mem = _load_memory()
    out = {
        "facts": list(reversed(mem["facts"]))[:MAX_FACTS],
        "fact_count": len(mem["facts"]),
        "session_count": len(mem["sessions"]),
    }
    if session_id:
        sess = mem["sessions"].get(session_id, {})
        out["session"] = {
            "message_count": len(sess.get("messages", [])),
            "pending": sess.get("pending"),
            "updated_at": sess.get("updated_at"),
        }
    return out


def clear_memory(session_id=None):
    with _MEM_LOCK:
        mem = _load_memory()
        if session_id:
            mem["sessions"].pop(session_id, None)
        else:
            mem["sessions"] = {}
            mem["facts"] = []
        _save_memory(mem)
    return True


# ======================== 感知层：槽位抽取 ========================
_NUM = r"(\d+(?:\.\d+)?)"
_SLOT_PATTERNS = {
    "daily_gain": [r"(?:日增重|日均增重|平均日增重|增重)[^\d]{0,6}" + _NUM,
                   r"增重[^\d]{0,4}" + _NUM],
    "milk_yield": [r"(?:日均产奶量|日产奶量|产奶量|奶量)[^\d]{0,6}" + _NUM],
    "fat": [r"(?:乳脂率|乳脂)[^\d]{0,6}" + _NUM],
    "protein": [r"(?:乳蛋白率|乳蛋白)[^\d]{0,6}" + _NUM],
    "parity": [r"(?:胎次|第)[^\d]{0,4}" + _NUM + r"[^\d]{0,2}胎"],
    "sheep_id": [r"(?:羊只编号|种羊编号|耳号|编号)[\s:：]*([A-Za-z0-9][A-Za-z0-9\-_]*)"],
    # 生产链参数
    "animal_id": [r"(?:个体编号|羊只编号|耳标号|耳标|个体)[\s:：]*([A-Za-z]{1,6}[-_]?\d{1,6}[A-Za-z0-9\-_]*)",
                  r"\b([A-Za-z]{1,4}\d{2,6})\b"],
    "weight_kg": [r"体重[^\d]{0,6}" + _NUM],
    "adg_kg": [r"(?:日增重|日均增重|平均日增重)[^\d]{0,6}" + _NUM],
    "area_ha": [r"(?:草场)?面积[^\d]{0,6}" + _NUM],
    "yield_kg_dm_per_ha": [r"(?:单位)?产草量[^\d]{0,6}" + _NUM],
}


def extract_slots(text):
    """从自然语言中抽取业务参数"""
    slots = {}
    for key, pats in _SLOT_PATTERNS.items():
        for pat in pats:
            m = re.search(pat, text)
            if m:
                slots[key] = m.group(1)
                break
    keypoints = {}
    for name in KEYPOINT_NAMES:
        m = re.search(re.escape(name) + r"[^\d]{0,6}" + _NUM, text)
        if m:
            keypoints[name] = float(m.group(1))
    if keypoints:
        slots["keypoints"] = keypoints
    return slots


def _merge_slots(base, extra):
    merged = dict(base or {})
    for k, v in (extra or {}).items():
        if k == "keypoints" and isinstance(v, dict):
            merged.setdefault("keypoints", {})
            merged["keypoints"].update(v)
        else:
            merged[k] = v
    return merged


def _bare_numbers(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def _fill_from_bare_numbers(skill, slots, text):
    """多轮补全：用户只回复数字时，按缺失参数顺序填充"""
    nums = _bare_numbers(text)
    if not nums:
        return slots
    out = dict(slots)
    missing = [p["key"] for p in skill["params"] if p["key"] not in out]
    for key, val in zip(missing, nums):
        if key == "keypoints":
            break
        out[key] = val
    return out


# ======================== 认知层：模块导航识别 ========================
_NAV_WORDS = ("打开", "进入", "跳转", "切换", "看看", "模块", "界面")
_NAV_TARGETS = [
    ("qa", ("知识问答", "问答模块", "问答")),
    ("breed", ("品种识别", "识别品种")),
    ("breeding", ("育种分析", "育种模块", "育种")),
    ("multiview", ("多视角", "点云")),
    ("behavior", ("行为分析", "行为")),
    ("milk", ("产奶分析", "产奶")),
    ("production", ("生产链管理", "生产链")),
    ("resource", ("资源与经营", "资源模块", "经营模块")),
    ("profile", ("性能测定", "性能测定模块")),
    ("alerts", ("气象预警", "告警中心", "告警")),
    ("experiment", ("算法改进", "算法对比", "实验对比")),
    ("collect", ("数据采集", "采集")),
    ("skills", ("技能库", "技能清单")),
    ("agentops", ("运行监控", "监控", "记忆库")),
    ("settings", ("API设置", "系统设置", "设置")),
    ("agent", ("智能体对话", "对话")),
]


def detect_navigation(text):
    """识别「打开某某模块」类导航意图，返回 module_id 或 None"""
    if not any(w in text for w in _NAV_WORDS):
        return None
    for module_id, names in _NAV_TARGETS:
        if any(n in text for n in names):
            return module_id
    return None


# ======================== 认知层：意图识别 ========================
def detect_intents(text):
    """返回按得分排序的技能列表（得分>0）"""
    scores = {}
    for s in SKILLS:
        score = 0
        for kw in s["keywords"]:
            if kw in text:
                score += 1
        for kw in s["strong_keywords"]:
            if kw in text:
                score += 2
        if score:
            scores[s["id"]] = score
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], SKILLS.index(SKILL_MAP[kv[0]])))
    intents = [SKILL_MAP[sid] for sid, _ in ranked]
    # 领域知识问答作为兜底：只有没有命中核心业务时才使用
    if not intents:
        intents = [SKILL_MAP["knowledge_qa"]]
    return intents


# ======================== 认知层：闲聊与追问 ========================
_CHITCHAT_WORDS = ("你好", "您好", "在吗", "谢谢", "感谢", "再见", "拜拜",
                   "早上好", "下午好", "晚上好", "嗨")

_EXPLAIN_WORDS = ("为什么", "怎么算", "怎么得出", "怎么来的", "依据", "原理",
                  "解释一下", "这个结果")
_RESULT_WORDS = ("结果", "等级", "指数", "评分", "分数", "特级", "一级",
                 "二级", "三级", "这个", "它")
_EXPLAIN_SHORT = ("怎么算的", "怎么算", "为什么", "依据是什么", "解释一下")

_DELTA_WORDS = ("改成", "改为", "再按", "还有", "补充", "更新", "调整", "这只")


def detect_chitchat(text):
    """短句问候/致谢，避免被兜底为知识问答"""
    t = text.strip()
    return len(t) <= 16 and any(w in t for w in _CHITCHAT_WORDS) and not extract_slots(t)


def is_followup_explain(text):
    """针对上一条结果的追问（为什么/怎么算/依据）"""
    t = text.strip()
    if len(t) > 24 or not any(w in t for w in _EXPLAIN_WORDS):
        return False
    return t in _EXPLAIN_SHORT or any(w in t for w in _RESULT_WORDS)


def looks_like_delta(text):
    """用户在当前结果上增补/修改参数"""
    return any(w in text for w in _DELTA_WORDS)


def explain_last(skill_id, slots):
    """解释上一次结果的算法口径与判定依据"""
    if skill_id == "breeding_index":
        used = len((slots or {}).get("keypoints") or {})
        return (f"【育种指数口径说明】\n"
                f"• 模型输入：日增重 + 10 项体尺（体高、体长、胸深、胸围、十字部高、"
                f"胸宽、腰宽、臀宽、管围、背宽）。\n"
                f"• 计算方式：标准化后输入育种回归模型，输出指数并限制在 50~150。\n"
                f"• 分级标准：>110 特级；102~110 一级；94~102 二级；≤94 三级。\n"
                f"• 本次实际使用体尺 {used} 项，未提供的项按祁连藏羊典型中位数填充，"
                f"因此结果存在一定估计误差，补齐 10 项体尺更准确。")
    if skill_id == "milk_analysis":
        return ("【产奶评分口径说明】\n"
                "• 4%标准乳 FCM = 0.4×产奶量 + 15×(乳脂率/100)×产奶量。\n"
                "• 综合评分 = 45×产量项 + 30×乳脂项 + 25×乳蛋白项，各项归一后截断到 0~100。\n"
                "• 分级参考：>45 优秀；35~45 良好；≤35 待改善。\n"
                "• 评分反映本轮乳成分水平，建议连续测定多次后看趋势。")
    if skill_id == "body_estimate":
        return ("【体尺估计口径说明】\n"
                "• 模型输入：日增重与胎次两项代理特征，输出 10 项体尺。\n"
                "• 输出经过标准化还原，属于模型估计值，不能替代实测。\n"
                "• 建议每季度抽测 10% 羊只，用实测数据校正模型偏差。")
    return "当前没有可解释的最近一次计算结果。你可以先让我评估育种指数或做产奶分析。"


# ======================== 安全护栏 ========================
_BLOCK_PATTERNS = ["投毒", "毒死", "人体实验", "给人吃", "自杀", "制作炸弹"]
_MEDICAL_PATTERNS = ["剂量", "用药", "抗生素", "处方", "注射", "药量", "打针"]
_OUT_OF_SCOPE = ["股票", "彩票", "天气预报", "写代码", "编程题", "电影推荐", "政治"]
_MEDICAL_NOTE = "提示：疾病请以兽医现场诊断为准，用药剂量须遵医嘱，本智能体不提供处方。"


def check_guardrails(text):
    """返回 (allowed, level, note)"""
    for bad in _BLOCK_PATTERNS:
        if bad in text:
            return False, "blocked", "该请求超出安全边界，祁小羊无法提供此类内容。"
    if any(k in text for k in _OUT_OF_SCOPE):
        return True, "out_of_scope", "该话题不在祁连藏羊养殖范围内，建议咨询养殖、育种或疾病防控问题。"
    if any(k in text for k in _MEDICAL_PATTERNS):
        return True, "medical", _MEDICAL_NOTE
    return True, "normal", ""


# ======================== 规划层 ========================
def build_plan(skill, slots):
    steps = [
        {"step": 1, "action": "理解意图", "detail": f"识别为「{skill['name']}」"},
        {"step": 2, "action": "校验参数", "detail": _slot_summary(skill, slots)},
        {"step": 3, "action": "调用工具", "detail": skill["description"]},
        {"step": 4, "action": "生成回答", "detail": "结合结果与数据来源给出建议"},
        {"step": 5, "action": "反思校验", "detail": "校验完整性、置信度与安全提示"},
    ]
    return steps


def _slot_summary(skill, slots):
    if not skill["params"]:
        return "无需额外参数"
    parts = []
    for p in skill["params"]:
        v = slots.get(p["key"])
        if p["key"] == "keypoints" and isinstance(v, dict):
            parts.append(f"体尺{len(v)}项")
        elif v is not None:
            parts.append(f"{p['label']}{v}{p.get('unit', '')}")
    return "、".join(parts) if parts else "参数待补全"


def _missing_params(skill, slots):
    missing = []
    for p in skill["params"]:
        if not p.get("required"):
            continue
        if p["key"] == "keypoints":
            kp = slots.get("keypoints") or {}
            if len(kp) < 3:
                missing.append("体尺（至少3项：体长、胸围、体高）")
            continue
        if p["key"] not in slots:
            missing.append(f"{p['label']}（{p.get('unit', '')}）")
    return missing


# ======================== 执行层：工具实现 ========================
def _load_keras(path, custom_objects=None):
    key = str(path)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            import tensorflow as tf
            _MODEL_CACHE[key] = tf.keras.models.load_model(
                key, custom_objects=custom_objects or None)
    return _MODEL_CACHE[key]


def _tool_knowledge_qa(args):
    from src.deepseek_qa import ask
    res = ask(args.get("question", ""), history=args.get("history"))
    return {"ok": True, "summary": res.get("answer", ""),
            "sources": [res.get("source", "")], "data": {}}


def _tool_milk(args):
    from src.milk_analysis import MilkSample, analyze
    sample = MilkSample(
        sheep_id=str(args.get("sheep_id") or "未命名"),
        milk_yield_kg=float(args["milk_yield"]),
        fat_rate_pct=float(args["fat"]),
        protein_rate_pct=float(args["protein"]),
    )
    r = analyze(sample)
    dims = r["dimensions"]
    dim_txt = "／".join(f"{k}:{v}" for k, v in dims.items() if v is not None)
    summary = (f"【产奶分析】\n"
               f"• FPCM（乳脂乳蛋白校正乳）：{r['fpcm']:.2f} kg\n"
               f"• 4%标准乳（FCM）：{r['fcm']:.2f} kg\n"
               f"• 综合评分：{r['score']:.1f} / 100（{r['level']}）\n"
               f"• 分项得分：{dim_txt}\n"
               f"• 饲喂建议：{r['advice']}")
    if r["warnings"]:
        summary = "⚠ " + "；".join(r["warnings"]) + "\n" + summary
    return {"ok": True, "summary": summary, "data": {
        "fpcm": r["fpcm"], "fcm": r["fcm"], "score": r["score"],
        "level": r["level"], "advice": r["advice"], "dimensions": dims},
        "sources": ["产奶分析：FPCM/FCM4 标准乳 + 文献参考区间评分（产量40%/乳脂20%/乳蛋白25%/乳品质15%）"]}


def _tool_breeding(args):
    import numpy as np
    daily_gain = float(args["daily_gain"])
    keypoints = args.get("keypoints") or {}
    feats = [daily_gain]
    for name in KEYPOINT_NAMES:
        feats.append(float(keypoints.get(name, DEFAULT_KEYPOINTS.get(name, 70))))
    arr = np.array([feats], dtype=np.float32)

    model_path = C.MODEL_DIR / "breeding_v2_resnet.keras"
    version = "v2_resnet"
    for path, ver in [(C.MODEL_DIR / "breeding_expanded_resnet.keras", "expanded_resnet"),
                      (C.MODEL_DIR / "breeding_expanded_mlp.keras", "expanded_mlp"),
                      (C.MODEL_DIR / "breeding_pointcloud.keras", "pointcloud"),
                      (C.MODEL_DIR / "breeding_v2.keras", "v2"),
                      (C.MODEL_DIR / "breeding.keras", "baseline")]:
        if not model_path.exists():
            model_path, version = path, ver
    if not model_path.exists():
        return {"ok": False, "summary": "育种模型尚未训练，请先在「系统设置」中启动模型训练。",
                "sources": [], "data": {}}

    model = _load_keras(model_path)
    y_mean, y_std = 100.15, 7.83
    if version == "v2_resnet":
        scaler_path = C.MODEL_DIR / "breeding_v2_scaler.json"
        if scaler_path.exists():
            with open(scaler_path, "r", encoding="utf-8") as f:
                sc = json.load(f)
            arr = (arr - np.array(sc["x_mean"], dtype=np.float32)) / np.array(sc["x_std"], dtype=np.float32)
            y_mean, y_std = float(sc["y_mean"]), float(sc["y_std"])
    raw = float(model.predict(arr, verbose=0)[0, 0])
    index_val = round(max(50.0, min(150.0, raw * y_std + y_mean)), 2)
    grade = ("特级" if index_val > 110 else "一级" if index_val > 102
             else "二级" if index_val > 94 else "三级")
    advice = ("该种羊综合育种指数优秀，建议作为核心种公羊使用。" if index_val > 110
              else "育种指数良好，可用于繁殖群。" if index_val > 102
              else "育种指数一般，建议观察后代表现再决定。" if index_val > 94
              else "育种指数偏低，建议淘汰或仅作商品羊使用。")
    used_kp = len(keypoints)
    missing_kp = 10 - used_kp
    margin = round(min(6.0, missing_kp * 0.6), 1) if missing_kp else 0.0
    range_text = (f"（估计区间 {round(max(50.0, index_val - margin), 2)} ~ "
                  f"{round(min(150.0, index_val + margin), 2)}）") if margin else "（10项体尺完整）"
    note = "" if used_kp >= 10 else (
        f"\n• 说明：{missing_kp} 项未提供体尺按藏羊典型中位数填充，结果仅供参考；"
        f"补齐10项体尺可获得更准确评估。")
    summary = (f"【育种指数评估】\n"
               f"• 育种指数：{index_val}（等级：{grade}）{range_text}\n"
               f"• 输入：日增重 {daily_gain:g} g/天，体尺 {used_kp} 项\n"
               f"• 选留建议：{advice}{note}")
    return {"ok": True, "summary": summary,
            "data": {"breeding_index": index_val, "grade": grade, "advice": advice,
                     "model_version": version, "uncertainty": margin,
                     "keypoints_used": used_kp},
            "sources": [f"育种模型 {version}"]}


def _tool_body(args):
    import numpy as np
    daily_gain = float(args["daily_gain"])
    parity = float(args.get("parity", 3))
    model_path = C.MODEL_DIR / "body_v2.keras"
    if not model_path.exists():
        model_path = C.MODEL_DIR / "body_regressor.keras"
    if not model_path.exists():
        return {"ok": False, "summary": "体尺模型尚未训练，请先在「系统设置」中启动模型训练。",
                "sources": [], "data": {}}
    model = _load_keras(model_path)
    raw = model.predict(np.array([[daily_gain, parity]], dtype=np.float32), verbose=0)[0]
    measures = {name: round(float(raw[i]) * 15 + 70, 2)
                for i, name in enumerate(KEYPOINT_NAMES)}
    lines = "、".join(f"{k} {v}cm" for k, v in measures.items())
    summary = (f"【体尺参数估计】\n"
               f"• 输入：日增重 {daily_gain:g} g/天，胎次 {parity:g}\n"
               f"• 预测体尺：{lines}\n"
               f"• 提示：模型估计值需结合实测复核。")
    return {"ok": True, "summary": summary, "data": measures,
            "sources": ["体尺回归模型"]}


def _tool_memory_write(args):
    text = args.get("fact", "").strip()
    if not text:
        return {"ok": False, "summary": "没有识别到需要记住的内容，请补充要保存的事实。",
                "sources": [], "data": {}}
    added = add_fact(text)
    msg = "已写入长期记忆。" if added else "该内容已在长期记忆中，无需重复保存。"
    return {"ok": True, "summary": f"【记忆写入】{msg}\n• 内容：{text}",
            "data": {"added": added}, "sources": ["长期记忆 data/agent_memory.json"]}


def _tool_memory_read(args):
    facts = list_facts()
    if not facts:
        summary = "【记忆读取】长期记忆为空。你可以说「记住：……」来添加。"
    else:
        lines = "\n".join(f"{i + 1}. {f['text']}（{f['created_at']}）"
                          for i, f in enumerate(facts))
        summary = f"【记忆读取】共 {len(facts)} 条长期记忆：\n{lines}"
    return {"ok": True, "summary": summary, "data": {"facts": facts},
            "sources": ["长期记忆 data/agent_memory.json"]}


def _tool_agent_status(args):
    st = agent_status()
    summary = (f"【祁小羊 · 智能体 自检】\n"
               f"• 身份：{PERSONA['full_name']} v{PERSONA['version']}\n"
               f"• 能力：{len(SKILLS)} 项技能，覆盖品种识别、育种、体尺、行为、产奶、"
               f"点云、实验对比、数据采集与知识问答\n"
               f"• 大模型：{'已连接 ' + C.DEEPSEEK_MODEL if st['llm_connected'] else '未配置（使用本地知识库）'}\n"
               f"• 记忆：长期事实 {st['memory']['fact_count']} 条，会话 {st['memory']['session_count']} 个\n"
               f"• 运行时长：{int(st['uptime_sec'])} 秒")
    return {"ok": True, "summary": summary, "data": st,
            "sources": ["智能体运行状态"]}


def _tool_experiment(args):
    """读取实验结果报告，汇总各任务基线/改进指标"""
    path = C.ROOT_DIR / "results" / "experiment_report.json"
    if not path.exists():
        return _guide_skill(SKILL_MAP["experiment_compare"])
    try:
        with open(path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return {"ok": False, "summary": f"实验报告读取失败：{e}", "sources": [], "data": {}}
    lines = []
    for task in report.get("tasks", []):
        base = task.get("metrics_baseline") or {}
        imp = task.get("metrics_improved") or {}
        if "accuracy" in imp:
            metrics = (f"准确率 {base.get('accuracy', 0):.3f} → {imp.get('accuracy', 0):.3f}，"
                       f"Macro-F1 {base.get('macro_f1', 0):.3f} → {imp.get('macro_f1', 0):.3f}")
        else:
            metrics = (f"MAE {base.get('mae', 0):.3f} → {imp.get('mae', 0):.3f}，"
                       f"R² {base.get('r2', 0):.3f} → {imp.get('r2', 0):.3f}")
        lines.append(f"• {task.get('task', '任务')}：{metrics}")
    summary = ("【算法改进对比】\n" + "\n".join(lines) +
               "\n• 数据划分：训练 70% / 验证 20% / 测试 10%，随机种子 42。")
    return {"ok": True, "summary": summary,
            "data": {"tasks": report.get("tasks", []), "meta": report.get("meta", {})},
            "sources": ["results/experiment_report.json"],
            "action": {"type": "open_module", "module_id": "experiment",
                       "module_title": SKILL_MAP["experiment_compare"]["module_title"]}}


def _guide_skill(skill):
    title = skill["module_title"]
    return {
        "ok": True,
        "summary": (f"【{skill['name']}】{skill['description']}。\n"
                    f"该能力需要上传图片/视频或交互式操作，我已为你准备「{title}」模块入口，"
                    f"点击下方按钮即可打开。"),
        "data": {},
        "sources": [skill["source"]],
        "action": {"type": "open_module", "module_id": skill["module_id"], "module_title": title},
    }


def _tool_weather(args):
    """气象预警：拉真实气象 → 规则评估 → 落库告警。"""
    from src import weather as W
    from src import alert_center as AC
    import config as C

    lat = float(args.get("lat") or C.WEATHER_DEFAULT_LAT)
    lon = float(args.get("lon") or C.WEATHER_DEFAULT_LON)
    stage = str(args.get("stage") or C.WEATHER_DEFAULT_STAGE)
    data = W.fetch_moji()
    if not data.get("ok"):
        data = W.fetch_weather(lat, lon)
    res = W.assess_from_qweather(data, stage=stage)
    if not res.get("ok"):
        msg = res.get("message") or res.get("error") or "气象数据不可用"
        return {"ok": False,
                "summary": f"【气象预警】{msg}\n可在「气象预警与告警中心」模块手动录入气温、风速、降水后评估。",
                "data": {}, "sources": ["气象预警引擎（未获取到真实气象数据时不作推断）"],
                "action": {"type": "open_module", "module_id": "alerts",
                           "module_title": "气象预警与告警中心"}}
    AC.sync_weather_alerts(res, source="智能体气象扫描", auto_resolve=True)
    m = res["metrics"]
    lines = [f"【气象预警】当前 {m['temp_c']}℃，风速 {m['wind_ms']} m/s（{m.get('wind_scale', 0):.0f} 级），"
             f"24h 降水 {m['precip_24h_mm']} mm，风寒温度 {res['wind_chill_c']}℃"
             + (f"，绵羊 THI {res['thi']}" if res.get("thi") is not None else ""),
             f"综合风险：{res['risk_score']} 分（{res['risk_grade']}）· "
             f"{res.get('signal_text', '无')}预警"]
    for r in res["risks"]:
        lines.append(f"· [{r['signal_text']}·{r['grade_text']}] {r['title']}：{r['detail']}")
    if not res["risks"]:
        lines.append("当前气象条件下未触发牧场风险规则。")
    outlook = res.get("outlook") or []
    if outlook:
        lines.append("未来 72h：" + "；".join(
            f"{d['date']} {d['signal_text']}（{(d.get('risks') or [{}])[0].get('title', '无风险')}）"
            for d in outlook))
    lines.append("以上告警已写入告警中心（同规则冷却去重，等级变化自动升级/降级，风险解除自动关闭）。")
    return {"ok": True, "summary": "\n".join(lines),
            "data": {"level": res["level"], "signal": res.get("signal"),
                     "risk_score": res["risk_score"], "thi": res.get("thi"),
                     "risks": res["risks"], "metrics": res["metrics"],
                     "outlook": outlook, "wind_chill_c": res["wind_chill_c"]},
            "sources": ["气象预警引擎：墨迹天气实时数据 + 四色预警规则"
                        "（国标分级 · 绵羊 THI · NWS 冷应激）"],
            "action": {"type": "open_module", "module_id": "alerts",
                       "module_title": "气象预警与告警中心"}}


def _tool_alerts(args):
    """告警查询：返回未处理告警与统计。"""
    from src import alert_center as AC
    items = AC.list_alerts("active", limit=10)
    st = AC.stats()
    if not items:
        summary = (f"【告警中心】当前无未处理告警。累计 {st['total']} 条，"
                   f"近 24 小时新增 {st['last_24h']} 条。")
    else:
        sg = st.get("active_by_signal") or {}
        lines = [f"【告警中心】当前 {st['active_total']} 条未闭环"
                 f"（红 {sg.get('red', 0)}、橙 {sg.get('orange', 0)}、"
                 f"黄 {sg.get('yellow', 0)}、蓝 {sg.get('blue', 0)}）"]
        for it in items:
            lines.append(f"· [{it.get('signal_text', '')}·{it['status_text']}] "
                         f"{it['title']} — {it['detail'][:60]}")
        if st.get("by_rule"):
            lines.append("规则分布：" + "、".join(
                f"{x['title']}×{x['count']}" for x in st["by_rule"][:3]))
        summary = "\n".join(lines)
    return {"ok": True, "summary": summary,
            "data": {"items": items, "stats": st},
            "sources": ["告警中心：SQLite 记录，四色分级 + 冷却去重 + 自动解除"],
            "action": {"type": "open_module", "module_id": "alerts",
                       "module_title": "气象预警与告警中心"}}


def _production_action():
    return {"type": "open_module", "module_id": "production", "module_title": "生产链管理"}


def _resource_action():
    return {"type": "open_module", "module_id": "resource", "module_title": "资源与经营"}


def _need_animal(label: str, resource: bool = False):
    return {"ok": False,
            "summary": f"【{label}】请提供个体编号（如 QL001）后再评估。",
            "data": {}, "sources": [],
            "action": _resource_action() if resource else _production_action()}


def _tool_health(args):
    from src import health as H
    aid = str(args.get("animal_id") or "").strip()
    if not aid:
        return _need_animal("健康预警")
    r = H.assess(aid)
    if not r.get("ok"):
        return {"ok": False, "summary": f"【健康预警】{r.get('message')}",
                "data": r, "sources": [], "action": _production_action()}
    lines = [f"【健康预警】个体 {aid}：风险分 {r['score']}（{r['level_text']}）",
             f"• 异常项：{'、'.join(r['flags']) or '无'}",
             f"• 疑似：{r['suspected']}", f"• 建议：{r['advice']}"]
    return {"ok": True, "summary": "\n".join(lines), "data": r,
            "sources": ["健康预警规则引擎（个体基线偏离 + 组合规则）"],
            "action": _production_action()}


def _tool_feeding(args):
    from src import feeding as F
    w = float(args.get("weight_kg") or 45)
    adg = float(args.get("adg_kg") or 0.15)
    r = F.formulate(w, adg, str(args.get("stage") or "growing"))
    if not r.get("ok"):
        return {"ok": False, "summary": f"【饲喂方案】{r.get('message')}",
                "data": r, "sources": [], "action": _production_action()}
    lines = [f"【饲喂方案】体重 {w}kg、日增重 {adg}kg",
             f"• 需要量：ME {r['requirements']['me_mj']} MJ、CP {r['requirements']['cp_g']} g、DMI {r['requirements']['dmi_kg']} kg"]
    for it in r["ration"]:
        lines.append(f"• {it['feed']}：{it['kg_fresh']} kg/天（{it['type']}）")
    lines.append(f"• 日成本 {r['total']['cost']} 元，30 天约 {r['cost_30d']} 元")
    return {"ok": True, "summary": "\n".join(lines), "data": r,
            "sources": ["饲喂配方模型（需要量 + 线性规划最低成本）"],
            "action": _production_action()}


def _tool_estrus(args):
    from src import breeding as B
    aid = str(args.get("animal_id") or "").strip()
    if not aid:
        return _need_animal("发情配种")
    r = B.assess(aid)
    if not r.get("ok"):
        return {"ok": False, "summary": f"【发情鉴定】{r.get('message')}",
                "data": r, "sources": [], "action": _production_action()}
    if r["is_estrus"]:
        w = r.get("breeding_window", {})
        summary = (f"【发情鉴定】个体 {aid} 判定发情，概率 {r['probability']}\n"
                   f"• 活动量峰值倍数 {r['peak_ratio']}\n"
                   f"• 配种窗口 {w.get('start')} ~ {w.get('end')}，最佳 {w.get('best')}")
    else:
        summary = f"【发情鉴定】个体 {aid} 未检测到发情特征（峰值倍数 {r['peak_ratio']}）"
    return {"ok": True, "summary": summary, "data": r,
            "sources": ["发情鉴定模型（活动量基线偏离）"],
            "action": _production_action()}


def _tool_growth(args):
    from src import growth as G
    aid = str(args.get("animal_id") or "").strip()
    if not aid:
        return _need_animal("生长预测", resource=True)
    r = G.assess(aid)
    if not r.get("ok"):
        return {"ok": False, "summary": f"【生长预测】{r.get('message')}",
                "data": r, "sources": [], "action": _resource_action()}
    summary = (f"【生长预测】个体 {aid}：当前 {r['current_kg']}kg，日增重 {r['adg_kg']}kg\n"
               f"• 30 天预测 {r['pred_30d_kg']}kg，60 天 {r['pred_60d_kg']}kg\n"
               f"• 距 {r['target_kg']}kg 出栏约 {r.get('days_to_target')} 天")
    return {"ok": True, "summary": summary, "data": r,
            "sources": ["生长模型（Gompertz 曲线拟合）"],
            "action": _resource_action()}


def _tool_pasture(args):
    from src import pasture as P
    area = float(args.get("area_ha") or 0)
    yield_ = float(args.get("yield_kg_dm_per_ha") or 0)
    if area <= 0 or yield_ <= 0:
        return {"ok": False, "summary": "【草场载畜】请提供草场面积与单位产草量。",
                "data": {}, "sources": [], "action": _resource_action()}
    r = P.carrying_capacity(area, yield_, heads=int(args.get("heads") or 0))
    summary = (f"【草场载畜】{r['area_ha']} hm²，可采食干物质 {r['available_dm_kg']}kg\n"
               f"• 理论载畜量 {r['capacity_su']} 羊单位，当前存栏 {r['stock_su']}，{r['status']}\n"
               f"• 建议轮牧 {r['rotation']['paddocks']} 个小区")
    return {"ok": True, "summary": summary, "data": r,
            "sources": ["草畜平衡模型"], "action": _resource_action()}


def _tool_trace(args):
    from src import traceability as T
    aid = str(args.get("animal_id") or "").strip()
    if not aid:
        return _need_animal("个体溯源", resource=True)
    r = T.build(aid)
    if not r.get("ok"):
        return {"ok": False, "summary": f"【个体溯源】{r.get('message')}",
                "data": r, "sources": [], "action": _resource_action()}
    a = r["animal"]
    summary = (f"【个体溯源】{a.get('ear_tag') or aid}（{aid}）\n"
               f"• 溯源码：{r['code']}\n"
               f"• 品种 {a.get('breed') or '—'}，日龄 {r.get('age_days')}，状态 {a.get('status')}\n"
               f"• 事件 {sum(r['event_counts'].values())} 条，观测 {r['observation_count']} 次")
    return {"ok": True, "summary": summary, "data": r,
            "sources": ["溯源档案（档案 + 观测 + 事件聚合）"],
            "action": _resource_action()}


_EXECUTORS = {
    "breeding_index": _tool_breeding,
    "milk_analysis": _tool_milk,
    "weather_alert": _tool_weather,
    "alert_center": _tool_alerts,
    "health_alert": _tool_health,
    "feeding_plan": _tool_feeding,
    "estrus_repro": _tool_estrus,
    "growth_forecast": _tool_growth,
    "pasture_carrying": _tool_pasture,
    "traceability": _tool_trace,
    "body_estimate": _tool_body,
    "knowledge_qa": _tool_knowledge_qa,
    "memory_write": _tool_memory_write,
    "memory_read": _tool_memory_read,
    "agent_status": _tool_agent_status,
    "breed_identify": lambda a: _guide_skill(SKILL_MAP["breed_identify"]),
    "behavior_analysis": lambda a: _guide_skill(SKILL_MAP["behavior_analysis"]),
    "multiview": lambda a: _guide_skill(SKILL_MAP["multiview"]),
    "experiment_compare": _tool_experiment,
    "data_collect": lambda a: _guide_skill(SKILL_MAP["data_collect"]),
}


def execute_skill(skill, slots, question, history=None):
    args = dict(slots)
    args["question"] = question
    args["history"] = history or []
    if skill["id"] == "memory_write":
        fact = re.sub(r"^(请)?(帮我)?(记住|记一下|记下来)[:：,，\s]*", "", question).strip()
        args["fact"] = fact
    executor = _EXECUTORS.get(skill["id"])
    if not executor:
        return {"ok": False, "summary": "该技能暂未开放。", "sources": [], "data": {}}
    try:
        return executor(args)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "summary": f"工具执行失败：{e}", "sources": [], "data": {}}


# ======================== 反思层 ========================
def reflect(results, slots):
    ok_all = all(r.get("ok") for r in results)
    completeness = 1.0
    confidence = 0.55 if ok_all else 0.3
    if ok_all and results:
        if any("体尺" in r.get("summary", "") and "未提供" in r.get("summary", "")
               for r in results):
            completeness = 0.8
        else:
            completeness = 1.0
        confidence = 0.9 if completeness >= 1.0 else 0.75
    has_source = all(bool(r.get("sources")) for r in results) if results else False
    notes = []
    if not has_source:
        notes.append("部分结果缺少数据来源标注，请谨慎使用。")
    if not ok_all:
        notes.append("存在执行失败的工具调用，已降级为建议性回答。")
    return {"confidence": round(confidence, 2), "completeness": completeness,
            "sources_ok": has_source, "notes": notes}


# ======================== 可观测层 ========================
def _append_trace(record):
    try:
        TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if TRACE_PATH.exists() and TRACE_PATH.stat().st_size > MAX_TRACE_BYTES:
            lines = TRACE_PATH.read_text(encoding="utf-8").splitlines()
            TRACE_PATH.write_text("\n".join(lines[-MAX_TRACE_LINES:]) + "\n",
                                  encoding="utf-8")
        with open(TRACE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def recent_traces(limit=20):
    if not TRACE_PATH.exists():
        return []
    try:
        lines = TRACE_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines[-limit * 2:]):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(out) >= limit:
            break
    return out


def agent_status():
    from src.deepseek_qa import is_connected
    mem = _load_memory()
    models = {
        "品种识别": (C.MODEL_DIR / "breed_cnn_v3.keras").exists()
                    or (C.MODEL_DIR / "breed_cnn_v2.keras").exists()
                    or (C.MODEL_DIR / "breed_cnn.keras").exists(),
        "行为分析": (C.MODEL_DIR / "behavior_v2.keras").exists() or (C.MODEL_DIR / "behavior.keras").exists(),
        "体尺估计": (C.MODEL_DIR / "body_v2.keras").exists() or (C.MODEL_DIR / "body_regressor.keras").exists(),
        "育种指数": any((C.MODEL_DIR / f).exists() for f in (
            "breeding_v2_resnet.keras", "breeding_expanded_resnet.keras",
            "breeding_expanded_mlp.keras", "breeding_pointcloud.keras",
            "breeding_v2.keras", "breeding.keras")),
    }
    return {
        "agent": {"name": PERSONA["name"], "full_name": PERSONA["full_name"],
                  "version": PERSONA["version"], "tagline": PERSONA["tagline"]},
        "uptime_sec": round(time.time() - _START_TS, 1),
        "started_at": datetime.fromtimestamp(_START_TS).strftime("%Y-%m-%d %H:%M:%S"),
        "skill_count": len(SKILLS),
        "llm_connected": is_connected(),
        "llm_model": C.DEEPSEEK_MODEL,
        "memory": {"fact_count": len(mem["facts"]), "session_count": len(mem["sessions"])},
        "models": models,
        "standards_count": len(AGENT_STANDARDS),
    }


# ======================== 对外接口：智能体主循环 ========================
def chat(message, session_id="default"):
    """智能体主入口：感知 → 认知 → 规划 → 执行 → 反思 → 记忆/可观测"""
    message = (message or "").strip()
    session_id = session_id or "default"
    trace_id = uuid.uuid4().hex[:12]
    t0 = time.time()

    if not message:
        return {"reply": "请告诉祁小羊你想做什么，例如：评估育种指数、分析产奶、查询羔羊痢疾防治。",
                "intent": None, "skills": [], "plan": [], "tool_calls": [],
                "sources": [], "action": None, "confidence": 0,
                "trace_id": trace_id, "latency_ms": 0, "suggestions": []}

    allowed, level, guard_note = check_guardrails(message)
    if not allowed:
        reply = guard_note
        _append_trace({"trace_id": trace_id, "ts": _now(), "session_id": session_id,
                       "input": message, "intent": "blocked", "skills": [],
                       "latency_ms": int((time.time() - t0) * 1000)})
        return {"reply": reply, "intent": "blocked", "skills": [], "plan": [],
                "tool_calls": [], "sources": [], "action": None, "confidence": 0,
                "trace_id": trace_id, "latency_ms": int((time.time() - t0) * 1000),
                "suggestions": ["羔羊痢疾怎么防治？", "帮我评估育种指数"]}

    session = get_session(session_id)
    pending = session.get("pending")

    # 用户取消未完成的参数补全
    if pending and message in ("取消", "算了", "不填了", "先不填了"):
        _set_pending(session_id, None)
        reply = "已取消当前的参数补全。你可以继续提问或打开其他模块。"
        _append_message(session_id, "user", message)
        _append_message(session_id, "assistant", reply)
        return {"reply": reply, "intent": None, "skills": [], "plan": [], "tool_calls": [],
                "sources": [], "action": None, "confidence": 1.0,
                "trace_id": trace_id, "latency_ms": int((time.time() - t0) * 1000),
                "suggestions": ["打开育种分析模块", "查询羔羊痢疾防治"]}

    # 模块导航意图：直接返回可点击的模块入口
    nav_id = detect_navigation(message)
    if nav_id:
        if pending:
            _set_pending(session_id, None)
        title = MODULE_TITLES.get(nav_id, nav_id)
        reply = f"已定位「{title}」模块，点击下方按钮直接打开。"
        _append_message(session_id, "user", message)
        _append_message(session_id, "assistant", reply)
        latency = int((time.time() - t0) * 1000)
        _append_trace({"trace_id": trace_id, "ts": _now(), "session_id": session_id,
                       "input": message, "intent": "navigation", "skills": [nav_id],
                       "tool_calls": [], "latency_ms": latency, "status": "ok"})
        return {"reply": reply, "intent": "navigation", "skill_name": "模块导航",
                "skills": [nav_id], "plan": [
                    {"step": 1, "action": "理解意图", "detail": f"识别为「模块导航」"},
                    {"step": 2, "action": "定位模块", "detail": title}],
                "tool_calls": [], "sources": [], "confidence": 1.0,
                "action": {"type": "open_module", "module_id": nav_id, "module_title": title},
                "trace_id": trace_id, "latency_ms": latency,
                "suggestions": _suggestions("knowledge_qa")}

    # 寒暄：短句问候/致谢直接回应，避免被兜底成知识问答
    if detect_chitchat(message):
        reply = ("你好，我是祁小羊。我可以做育种指数评估、产奶分析、体尺估计，"
                 "也能查询祁连藏羊养殖与疾病防控问题，或直接打开对应功能模块。\n"
                 "你可以说：评估育种指数：日增重 280，体长 84.8，胸围 99.4，体高 72.9。")
        _append_message(session_id, "user", message)
        _append_message(session_id, "assistant", reply)
        latency = int((time.time() - t0) * 1000)
        _append_trace({"trace_id": trace_id, "ts": _now(), "session_id": session_id,
                       "input": message, "intent": "chitchat", "skills": [],
                       "tool_calls": [], "latency_ms": latency, "status": "ok"})
        return {"reply": reply, "intent": "chitchat", "skill_name": "寒暄",
                "skills": [], "plan": [], "tool_calls": [], "sources": [],
                "action": None, "confidence": 1.0, "trace_id": trace_id,
                "latency_ms": latency, "suggestions": _suggestions("knowledge_qa")}

    # 追问上一条结果的判定口径
    ctx = get_context(session_id)
    if ctx and is_followup_explain(message) and not extract_slots(message):
        reply = explain_last(ctx.get("skill_id"), ctx.get("slots") or {})
        _append_message(session_id, "user", message)
        _append_message(session_id, "assistant", reply)
        latency = int((time.time() - t0) * 1000)
        _append_trace({"trace_id": trace_id, "ts": _now(), "session_id": session_id,
                       "input": message, "intent": "explain",
                       "skills": [ctx.get("skill_id", "")], "tool_calls": [],
                       "latency_ms": latency, "status": "ok"})
        return {"reply": reply, "intent": "explain", "skill_name": "结果解释",
                "skills": [ctx.get("skill_id", "")], "plan": [], "tool_calls": [],
                "sources": [], "action": None, "confidence": 0.95,
                "trace_id": trace_id, "latency_ms": latency,
                "suggestions": _suggestions(ctx.get("skill_id", ""))}

    slots = extract_slots(message)

    # 多轮补全：优先沿用待补全的技能
    if pending:
        skill = SKILL_MAP.get(pending.get("skill_id"))
        if skill:
            slots = _merge_slots(pending.get("slots"), slots)
            slots = _fill_from_bare_numbers(skill, slots, message)
            intents = [skill]
        else:
            intents = detect_intents(message)
    else:
        intents = detect_intents(message)
        # 多意图：出现并列连接词且命中多个核心技能时按顺序执行
        if any(w in message for w in ("并", "同时", "还要", "顺便")) and len(intents) > 1:
            intents = intents[:2]
        else:
            intents = intents[:1]

    skill = intents[0]

    # 同一技能的增量修改：沿用上一次参数，只覆盖本次提供的项
    if (not pending and ctx.get("skill_id") == skill["id"]
            and skill["params"] and looks_like_delta(message)):
        slots = _merge_slots(ctx.get("slots") or {}, slots)

    missing = _missing_params(skill, slots)

    if missing:
        _set_pending(session_id, {"skill_id": skill["id"], "slots": slots})
        _append_message(session_id, "user", message)
        ask_text = "、".join(missing)
        reply = (f"要完成「{skill['name']}」，还需要：{ask_text}。\n"
                 f"请直接回复数值即可，例如：日增重 280，体长 84.8，胸围 99.4，体高 72.9。")
        _append_message(session_id, "assistant", reply)
        plan = build_plan(skill, slots)
        plan.insert(1, {"step": 2, "action": "参数补全", "detail": f"缺少：{ask_text}"})
        _append_trace({"trace_id": trace_id, "ts": _now(), "session_id": session_id,
                       "input": message, "intent": skill["id"], "skills": [skill["id"]],
                       "latency_ms": int((time.time() - t0) * 1000), "status": "awaiting_slots"})
        return {"reply": reply, "intent": skill["id"], "skill_name": skill["name"],
                "skills": [s["id"] for s in intents], "plan": plan, "tool_calls": [],
                "sources": [], "action": None, "confidence": 0.4,
                "missing_slots": missing, "trace_id": trace_id,
                "latency_ms": int((time.time() - t0) * 1000),
                "suggestions": ["日增重 280，体长 84.8，胸围 99.4，体高 72.9",
                                "取消，改为查询羔羊痢疾防治"]}

    _set_pending(session_id, None)

    history = [m for m in session.get("messages", []) if m.get("content")][-6:]
    results, tool_calls = [], []
    for sk in intents:
        if sk["id"] == "knowledge_qa" and len(intents) > 1:
            continue
        res = execute_skill(sk, slots, message, history)
        results.append(res)
        tool_calls.append({
            "skill": sk["id"], "name": sk["name"],
            "ok": bool(res.get("ok")),
            "summary": res.get("summary", "")[:60],
        })

    if results and all(r.get("ok") for r in results) and skill.get("params"):
        _set_context(session_id, skill["id"], slots)

    reflection = reflect(results, slots)
    sections, sources, action = [], [], None
    for res in results:
        sections.append(res.get("summary", ""))
        sources.extend(res.get("sources", []))
        if res.get("action"):
            action = res["action"]
    if not action and skill.get("module_id"):
        action = {"type": "open_module", "module_id": skill["module_id"],
                  "module_title": MODULE_TITLES.get(skill["module_id"], skill["name"])}

    reply = "\n\n".join(s for s in sections if s)
    if guard_note:
        reply += "\n\n" + guard_note
    if reflection["notes"]:
        reply += "\n\n【反思提示】" + "；".join(reflection["notes"])
    if sources:
        uniq = list(dict.fromkeys(s for s in sources if s))
        reply += "\n\n【数据来源】" + "；".join(uniq)

    plan = build_plan(skill, slots)
    latency = int((time.time() - t0) * 1000)

    _append_message(session_id, "user", message)
    _append_message(session_id, "assistant", reply)

    _append_trace({
        "trace_id": trace_id, "ts": _now(), "session_id": session_id,
        "input": message, "intent": skill["id"],
        "skills": [s["id"] for s in intents],
        "plan_steps": len(plan), "tool_calls": tool_calls,
        "confidence": reflection["confidence"], "latency_ms": latency,
        "sources": list(dict.fromkeys(s for s in sources if s)),
        "status": "ok" if results and all(r.get("ok") for r in results) else "degraded",
    })

    return {
        "reply": reply, "intent": skill["id"], "skill_name": skill["name"],
        "skills": [s["id"] for s in intents], "plan": plan,
        "tool_calls": tool_calls, "sources": list(dict.fromkeys(s for s in sources if s)),
        "action": action, "confidence": reflection["confidence"],
        "completeness": reflection["completeness"],
        "missing_slots": [], "trace_id": trace_id, "latency_ms": latency,
        "suggestions": _suggestions(skill["id"]),
    }


def _suggestions(skill_id):
    base = {
        "breeding_index": ["分析产奶：产奶量 1.2，乳脂率 6.8，乳蛋白率 5.2", "打开育种分析模块"],
        "milk_analysis": ["评估育种指数：日增重 280，体长 84.8，胸围 99.4", "打开产奶分析模块"],
        "body_estimate": ["评估育种指数：日增重 280", "打开育种分析模块"],
        "knowledge_qa": ["评估育种指数：日增重 280，体长 84.8，胸围 99.4",
                         "分析产奶：产奶量 1.2，乳脂率 6.8，乳蛋白率 5.2"],
        "breed_identify": ["打开品种识别模块", "祁连藏羊有什么品种特征？"],
        "experiment_compare": ["打开算法改进对比模块", "查看实验报告", "行为分析为什么提升？"],
        "agent_status": ["查看智能体状态", "打开技能库", "你还记得什么？"],
        "memory_write": ["查看长期记忆", "评估育种指数：日增重 280"],
        "memory_read": ["记住：我的羊场在祁连县八宝镇", "打开运行监控"],
        "explain": ["评估育种指数：日增重 280，体长 84.8，胸围 99.4",
                    "分析产奶：产奶量 1.2，乳脂率 6.8，乳蛋白率 5.2"],
    }
    return base.get(skill_id, ["评估育种指数：日增重 280", "查询羔羊痢疾防治", "查看智能体状态"])


def profile():
    role = get_role()
    return {
        "persona": PERSONA,
        "standards": AGENT_STANDARDS,
        "skills": skills(),
        "version": C.AGENT_VERSION,
        "role": {
            "id": role["id"], "name": role["name"], "emoji": role["emoji"],
            "tagline": role["tagline"], "focus_modules": role.get("focus_modules", {}),
            "recommended_skills": role.get("recommended_skills", []),
        },
        "roles": all_roles(),
    }


def skills():
    """返回当前角色可见的技能列表（内置 + 自定义，按角色可见 modules 与 roles 过滤）"""
    role = get_role()
    return merge_skills_for_role(role["id"])
