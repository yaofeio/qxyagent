# -*- coding: utf-8 -*-
"""
TensorFlow / Keras 模型定义
=========================================================
覆盖祁小羊 · 智能体的五个学习型功能：
  1) build_breed_cnn()        羊只品种识别（轻量CNN，5分类）
  2) build_behavior_model()   羊只行为分析（Conv1D + BiLSTM，5分类）
  3) build_body_regressor()   体尺参数估计（MLP多输出回归，10项体尺）
  4) build_milk_model()       产奶综合评分（MLP回归）
  5) build_breeding_model()   育种指数估计（MLP回归）

全部为小模型，Windows 笔记本 CPU 可训练。
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 屏蔽 TF 冗余日志

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

import config as C

tf.random.set_seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)


# =========================================================
# 1) 品种识别：轻量 CNN（RGB图像 → 5 品种 softmax）
# =========================================================
def build_breed_cnn(input_size=C.IMAGE_SIZE, n_classes=None, dropout=0.3):
    n_classes = n_classes or len(C.BREED_CLASSES)
    h, w = input_size
    inp = Input(shape=(h, w, 3), name="sheep_image")
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax", name="breed_prob")(x)
    model = Model(inp, out, name="breed_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.TRAIN_DEFAULTS["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# =========================================================
# 2) 行为分析：Conv1D + BiLSTM（三轴加速度窗口 → 5 行为）
# =========================================================
def build_behavior_model(seq_len=C.SEQ_LEN, n_features=C.SEQ_FEATURES, dropout=0.3):
    inp = Input(shape=(seq_len, n_features), name="accel_window")
    x = layers.Conv1D(32, 5, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(48, 3, padding="same", activation="relu")(x)
    x = layers.Bidirectional(layers.LSTM(32, return_sequences=False))(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(len(C.BEHAVIOR_CLASSES), activation="softmax", name="behavior_prob")(x)
    model = Model(inp, out, name="behavior_convlstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.TRAIN_DEFAULTS["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# =========================================================
# 3) 体尺参数估计：MLP（日增重等代理特征 → 10 项体尺，多输出回归）
# =========================================================
def build_body_regressor(n_proxy=2, n_measures=None):
    n_measures = n_measures or len(C.KEYPOINT_NAMES)
    inp = Input(shape=(n_proxy,), name="proxy_features")  # [日增重, 胎次]
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_measures, name="body_measures")(x)
    model = Model(inp, out, name="body_measure_regressor")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.TRAIN_DEFAULTS["learning_rate"]),
                  loss="mse", metrics=["mae"])
    return model


# =========================================================
# 4) 产奶综合评分：MLP（产奶量/乳脂率/乳蛋白率 → 综合评分 0-100）
# =========================================================
def build_milk_model():
    inp = Input(shape=(3,), name="milk_features")  # 产量、乳脂率、乳蛋白率
    x = layers.Dense(32, activation="relu")(inp)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, name="milk_score")(x)
    model = Model(inp, out, name="milk_score_regressor")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.TRAIN_DEFAULTS["learning_rate"]),
                  loss="mse", metrics=["mae"])
    return model


def fcm_4pct(milk_yield, fat_rate):
    """4% 标准乳（FCM）公式：FCM = 0.4×M + 15×F×M
    M=产奶量(kg), F=乳脂率(小数)

    统一委托给 src.milk_analysis，保证训练标签与线上推理同一套口径。
    """
    from src.milk_analysis import fcm_4pct as _fcm
    return _fcm(milk_yield, fat_rate)


def milk_target_score(df):
    """由产奶量、乳脂率、乳蛋白率构造 0-100 综合评分（训练标签）。

    委托给 src.milk_analysis.score_records：与 /api/milk 线上评分同源，
    采用文献参考区间打分（产量40% / 乳脂20% / 乳蛋白25% 归一化），
    避免训练标签与线上评分口径漂移。
    """
    from src.milk_analysis import score_records
    return score_records(df)


# =========================================================
# 5) 育种指数估计：MLP（日增重 + 10 体尺 → 育种指数）
# =========================================================
def build_breeding_model(n_features=None):
    n_features = n_features or (1 + len(C.KEYPOINT_NAMES))
    inp = Input(shape=(n_features,), name="breeding_features")
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, name="breeding_index")(x)
    model = Model(inp, out, name="breeding_index_regressor")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.TRAIN_DEFAULTS["learning_rate"]),
                  loss="mse", metrics=["mae"])
    return model


# =========================================================
# 通用训练回调：保存模型
# =========================================================
def save_model(model, filename):
    path = C.MODEL_DIR / filename
    model.save(path)
    return path


def model_summary_card():
    """返回全部模型的结构说明（供主程序展示）"""
    return [
        ("品种识别CNN", "128×128×3 RGB → 5品种概率", "breed_cnn.keras"),
        ("行为分析ConvLSTM", "48×3 加速度窗口 → 5行为概率", "behavior.keras"),
        ("体尺估计MLP", "日增重/胎次 → 10项体尺", "body_regressor.keras"),
        ("产奶评分MLP", "产量/乳脂/乳蛋白 → 综合评分", "milk.keras"),
        ("育种指数MLP", "日增重+10体尺 → 育种指数", "breeding.keras"),
    ]
