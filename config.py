# -*- coding: utf-8 -*-
"""
祁小羊 · 智能体 —— 全局配置
=========================================================
模型名称：祁小羊 · 智能体
技术支持：甘肃农业大学信息科学技术学院

数据集划分（长期约束）：训练 70% / 验证 20% / 测试 10%
运行环境：Windows 笔记本，TensorFlow CPU 即可运行
"""
from pathlib import Path

# ---------------- 基础信息 ----------------
AGENT_NAME = "祁小羊"
AGENT_FULL_NAME = "祁小羊 · 智能体"
AGENT_VERSION = "2.0"
AGENT_TAGLINE = "祁连藏羊智慧养殖智能体"
AGENT_MOTTO = "感知 · 规划 · 行动 · 反思"
MODEL_NAME = AGENT_FULL_NAME
TECH_SUPPORT = "甘肃农业大学信息科学技术学院"

# ---------------- 数据集元信息 ----------------
DATA_COLLECTOR = "甘肃农业大学信息科学技术学院"
DATASET_META = {
    "collector": DATA_COLLECTOR,
    "species": "藏羊（高原型藏系绵羊）",
    "split_ratio": {"train": 0.70, "val": 0.20, "test": 0.10},
}

RANDOM_SEED = 42

# ---------------- 目录结构 ----------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # 原始采集数据
PROCESSED_DIR = DATA_DIR / "processed"  # 清洗整理后的数据集
ANNOTATION_DIR = RAW_DIR / "annotations"  # 前端导出的多视角标注JSON
POINTCLOUD_LABEL_DIR = RAW_DIR / "pointcloud_labels"  # 点云人工分割标记标签JSON
IMAGE_DIR = RAW_DIR / "images"          # 品种识别图像
POINTCLOUD_DIR = RAW_DIR / "pointclouds"  # 多视角点云
MODEL_DIR = ROOT_DIR / "models"         # 训练好的模型
LOG_DIR = ROOT_DIR / "logs"

for _d in (RAW_DIR, PROCESSED_DIR, ANNOTATION_DIR, POINTCLOUD_LABEL_DIR,
           IMAGE_DIR, POINTCLOUD_DIR, MODEL_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- 告警中心与气象监测 ----------------
ALERT_DB = DATA_DIR / "alerts.db"          # 告警 SQLite 存储
WEATHER_DB = DATA_DIR / "weather.db"       # 气象观测存储（实时气象/自建站）
LIVESTOCK_DB = DATA_DIR / "livestock.db"   # 个体档案与时序观测
SALES_DB = DATA_DIR / "sales.db"           # 羊只销售台账与市场行情缓存
ALERT_COOLDOWN_HOURS = 6                   # 同规则告警冷却（小时），防重复刷屏
# 牧场默认坐标（青海省海北州祁连县，可由前端传入覆盖）
WEATHER_DEFAULT_LAT = 38.176
WEATHER_DEFAULT_LON = 100.244
WEATHER_DEFAULT_STAGE = "adult"            # adult 成羊 / lamb 羔羊

# ---------------- 功能标签体系 ----------------
# 品种识别类别（主品种：白藏羊，真实样本来源：青海祁连藏羊产业发展研究院）
BREED_CLASSES = ["白藏羊", "青海祁连藏羊", "湖羊", "萨能奶山羊", "小尾寒羊", "杜泊羊"]

# 行为类别（行为分析）
BEHAVIOR_CLASSES = ["采食", "反刍", "站立", "卧息", "行走"]

# 10 个体尺关键点 / 体尺指标（对应图片3.6）
KEYPOINT_NAMES = ["体高", "体长", "胸深", "胸围", "十字部高",
                  "胸宽", "腰宽", "臀宽", "管围", "背宽"]

# 多视角配置
VIEW_MODES = {
    2: ["视角1_正侧", "视角2_前侧"],
    3: ["左视图", "顶视图", "右视图"],
    8: [f"视角{i}" for i in range(1, 9)],
}

# ---------------- 数据规格 ----------------
IMAGE_SIZE = (128, 128)        # 品种识别输入尺寸（CPU友好）
SEQ_LEN = 48                  # 行为序列长度（加速度窗口）
SEQ_FEATURES = 3              # x/y/z 三轴加速度

# 三视角点云数据集规格（对应图片3.6）
DATASET_SPEC = {
    "n_individuals": 82,       # 82 只羊
    "n_pointclouds": 357,      # 357 个点云
    "n_keypoints": 10,
}

# ---------------- DeepSeek API ----------------
# 也可通过环境变量 DEEPSEEK_API_KEY 提供
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_TIMEOUT = 45          # 单次问答超时（秒）
DEEPSEEK_SYSTEM_PROMPT = (
    "你是祁小羊 · 智能体，由甘肃农业大学信息科学技术学院开发，"
    "是面向青海省祁连藏羊智慧养殖的智能体。"
    "你的知识聚焦于祁连藏羊的养殖管理、品种特征、繁殖育种、"
    "饲喂营养、疾病防控与产品加工。"
    "回答时先判断用户意图，再给出可执行的步骤；涉及数据与结论必须注明来源；"
    "疾病以兽医现场诊断为准，用药须遵医嘱。请准确、简洁、实用地回答。"
)

# ---------------- 训练超参数（默认值，CPU友好） ----------------
TRAIN_DEFAULTS = dict(
    epochs=10,
    batch_size=16,
    learning_rate=2e-4,
)
