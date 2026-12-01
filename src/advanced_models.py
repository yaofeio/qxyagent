# -*- coding: utf-8 -*-
"""
祁小羊 · 智能体 —— 改进算法模型（v2）
=========================================================
运行环境：Windows 笔记本 CPU 即可训练

模块总览
-----------------------------------------------------------------
本文件定义 3 类改进模型，与基线（tf_models.py）逐任务对标：

  ┌──────────────┬───────────────────┬──────────────────────────┐
  │ 任务         │ 基线模型           │ 改进模型（本文件）         │
  ├──────────────┼───────────────────┼──────────────────────────┤
  │ 品种识别     │ 轻量CNN            │ SE通道注意力CNN v2        │
  │ 行为分析     │ Conv1D+BiLSTM      │ TCN膨胀因果卷积+注意力池化│
  │ 表格回归×3   │ 浅层MLP            │ 残差MLP                   │
  └──────────────┴───────────────────┴──────────────────────────┘

各模型函数返回 (model, aux_dict) 二元组：
  - model: 可直接 .fit() / .predict() 的 Keras Model
  - aux_dict: 供 src/interp.py 做可解释性分析所需的子模型句柄
    （如 feat_model / head_model / attn_model）

【完整推理链条】（为什么这样改 → 理论依据 → 预期收益 → 可解释性验证）
----------------------------------------------------------------
① 问题诊断（基线瓶颈）
   - 品种CNN：无输入归一化、无数据增强、各特征通道等权处理，
     小样本下对亮度/姿态变化敏感，易过拟合。
   - 行为ConvLSTM：BiLSTM串行计算慢、梯度链路长；行为的核心线索是
     "周期性局部模式"（采食咀嚼节律、行走步态节律），普通卷积+循环
     结构对多尺度周期的建模不够直接；末层直接取最后时刻，丢失关键时间步。
   - 表格MLP：网络较浅容量不足，且固定学习率在小样本上易收敛到次优。

② 方法选择与理论依据（对症下药）
   - SE通道注意力（Squeeze-Excitation, Hu et al., CVPR 2018）：
     通过"全局平均池化→压缩→激励"自适应重标定每个通道的权重，
     让网络突出毛色纹理/体形轮廓等高信息通道、抑制背景通道。
   - 输入归一化 + 数据增强（随机翻转/旋转/亮度）：
     扩充有效样本分布，提升对真实拍摄条件变化的鲁棒性。
   - 标签平滑（Szegedy et al., 2016）：抑制对训练样本的过度自信，
     缓解小数据过拟合。
   - TCN 膨胀因果卷积（Bai et al., 2018）：感受野随深度指数增长
     （dilation=1,2,4,8 → 覆盖整段48步序列），可并行、梯度更稳定；
     残差连接（He et al., 2016）保证深层网络性能不退化。
   - 注意力池化：对时间步学习软权重再加权求和，替代"取最后时刻"，
     使模型聚焦关键时间步（如咀嚼峰、步态冲击），并天然输出可解释权重。
   - 残差MLP + BN/Dropout + 早停 + 平台期学习率衰减：
     加深网络而不退化，验证集驱动的自适应优化防止过拟合与次优收敛。

③ 实验设计（控制变量）
   基线与改进模型使用：同一份 70/20/10 数据划分、同一随机种子、
   相同的最大训练轮数；改进组额外采用早停与学习率调度（属于方法本身）。
   在同一测试集上评估，差异即可归因于算法改进。

④ 可解释性验证（见 src/interp.py）
   - 品种CNN → Grad-CAM 热力图：定位模型关注的图像区域，核对是否落在
     羊只躯干/头部等品种特征部位。
   - 行为TCN → 注意力权重：输出关键时间步与主导周期（FFT），
     核对是否与对应行为的节律一致。
   - 表格回归 → 置换重要性（Permutation Importance）：打乱某特征后
     误差上升越多，说明该特征贡献越大，给出可解释的特征贡献排序。

⑤ 结论生成
   experiments.py 在统一测试集上输出 基线/改进 指标对比与提升幅度，
   并将上述推理链连同实验证据一并写入 results/experiment_report.json。
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 屏蔽TF冗余日志（仅保留ERROR级别）

import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import MobileNetV2

import config as C


def set_seed(seed=None):
    """设置全局随机种子，确保基线与改进模型在同一数据划分上可复现。

    参数
    ----
    seed : int or None
        随机种子。None 时使用 config.RANDOM_SEED（默认42）。
        在 experiments.py 中，基线和改进模型训练前各调用一次 set_seed()，
        保证两组模型初始化权重、数据增强随机性起点完全一致，
        从而使后续指标差异可归因于算法结构而非随机初始化。

    返回
    ----
    None （仅产生副作用：设置 TF 和 NumPy 全局随机状态）
    """
    seed = C.RANDOM_SEED if seed is None else seed
    tf.random.set_seed(seed)
    np.random.seed(seed)


import numpy as np  # noqa: E402  （置于TF之后，规避Windows DLL冲突）


# =========================================================
# 1) 品种识别 v2：SE通道注意力CNN + 输入归一化 + 数据增强
# =========================================================
# 改进目标：在 5 类藏羊/湖羊/萨能/小尾寒羊/杜泊分类任务上提升准确率
#
# 数据流：
#   输入图像 (H, W, 3) uint8 [0,255]
#     → Rescaling → [0,1] float32
#     → 随机增强（训练期） → 翻转/旋转/亮度扰动
#     → 3×[Conv2D-BN-SE-MaxPool] → 多尺度空间特征 (h/8, w/8, 64)
#     → GlobalAvgPool → (64,)
#     → Dense64 + Dropout → logits (n_classes,)
#     → Softmax → 品种概率分布
#
# 可解释性输出：feat_model 提取最后一层卷积特征图，
#   head_model 以特征图为输入输出 logits，供 Grad-CAM 计算梯度。


def _se_block(x, ratio=4, name=None):
    """Squeeze-Excitation 通道注意力块（Hu et al., CVPR 2018）。

    推理逻辑
    --------
    1. Squeeze（压缩）：对 H×W 空间维做全局平均池化，将每个通道
       压缩为一个标量，得到通道描述向量 (c,)，聚合全局信息。
    2. Excitation（激励）：两层全连接先压缩到 c/ratio 维（瓶颈），
       再恢复到 c 维，用 Sigmoid 输出 0-1 的通道权重。
       - 瓶颈降维降低参数量，同时学习通道间非线性依赖关系。
       - Sigmoid 保证权重在 [0,1]，起到门控作用。
    3. Reweighting（重标定）：将通道权重 (1,1,c) 逐通道乘回原始特征图，
       高信息通道权重接近1（保留），低信息通道权重接近0（抑制）。

    参数
    ----
    x : Keras Tensor, 形状 (batch, H, W, C)
        卷积+BN 后的特征图，C 为通道数。
    ratio : int, default 4
        瓶颈压缩比。FC中间维度 = max(C // ratio, 4)。
        ratio 越大压缩越强、参数越少但表达能力下降；
        4 是原论文推荐值，在小型CNN（C=16~64）上平衡良好。
    name : str or None
        Multiply 层的名称，便于后续 get_layer 取出特征图做 Grad-CAM。

    返回
    ----
    Keras Tensor, 形状 (batch, H, W, C) —— 与输入相同，但各通道已被自适应加权。
    """
    c = int(x.shape[-1])
    # --- Squeeze: 空间维全局平均池化 → 通道描述向量 (batch, C) ---
    s = layers.GlobalAveragePooling2D()(x)
    # --- Excitation: 瓶颈FC学习通道权重 (batch, C/r) → (batch, C) ---
    s = layers.Dense(max(c // ratio, 4), activation="relu")(s)
    s = layers.Dense(c, activation="sigmoid")(s)
    # --- Reshape: (batch, C) → (batch, 1, 1, C) 以便广播乘 ---
    s = layers.Reshape((1, 1, c))(s)
    # --- Reweighting: 逐通道缩放原特征图 ---
    return layers.Multiply(name=name)([x, s])


def build_breed_cnn_v2(input_size=C.IMAGE_SIZE, n_classes=None, dropout=0.3):
    """构建品种识别改进CNN（SE注意力 + 数据增强 + 标签平滑）。

    与基线 build_breed_cnn() 的关键差异
    -----------------------------------
    | 改进点               | 基线                     | v2                          |
    |----------------------|--------------------------|-----------------------------|
    | 输入归一化           | 无（直接0-255进入网络）   | Rescaling 1/255 → [0,1]     |
    | 数据增强             | 无                       | 随机水平翻转/旋转±5%/亮度±10%|
    | 通道注意力           | 无（通道等权）           | 每段Conv后接SE块            |
    | 损失函数             | sparse_categorical_ce   | CategoricalCE + 标签平滑0.05|
    | 学习率               | 固定2e-4                 | 初始1e-3 + 平台期衰减        |
    | 可解释性             | 无                       | feat_model + head_model     |

    参数
    ----
    input_size : tuple (H, W), default config.IMAGE_SIZE=(128,128)
        输入图像分辨率。CPU友好尺寸，H=W=128时三段Pool后特征图为16×16。
    n_classes : int or None
        分类数。None 时自动取 config.BREED_CLASSES 长度（5类）。
    dropout : float, default 0.3
        全连接层 Dropout 比率。小数据集易过拟合，0.3 是常用正则强度。

    返回
    ----
    (model, aux_dict) 二元组：
      model     : Keras Model, 输入 (H,W,3) → 输出 (n_classes,) 概率
      aux_dict  : {
        "feat_model": Model, 输入图像 → 输出最后一层SE特征图 (b,h,w,64)
                        （供 interp.gradcam_cam 提取卷积特征图）
        "head_model": Model, 输入特征图 (h,w,64) → 输出 logits (n_classes,)
                        （供 interp.gradcam_cam 计算 logits 对特征图的梯度）
      }

    推理链条
    --------
    输入归一化 → 各像素在统一尺度[0,1]上分布，使BN统计量稳定、
    梯度尺度一致 → 数据增强扩充有效样本分布，模拟真实拍摄条件变化 →
    SE注意力让模型自适应突出毛色纹理/体形轮廓等品种特征通道、
    抑制背景干扰通道 → 标签平滑缓解小数据过度自信 →
    logits与Softmax分离使Grad-CAM可对类别得分直接求导 →
    可解释性验证：热力图应落在羊只躯干/头部（品种特征部位）。
    """
    n_classes = n_classes or len(C.BREED_CLASSES)
    h, w = input_size
    # --- 输入层：原始 uint8 图像 ---
    inp = Input(shape=(h, w, 3), name="sheep_image")
    # --- 归一化：[0,255] → [0,1] ---
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inp)
    # --- 数据增强（仅训练期生效，推理时自动跳过） ---
    x = layers.RandomFlip("horizontal", name="aug_flip")(x)        # 水平翻转
    x = layers.RandomRotation(0.05, name="aug_rot")(x)             # ±5%旋转
    x = layers.RandomBrightness(0.1, value_range=(0.0, 1.0),
                                name="aug_bright")(x)              # ±10%亮度

    # --- 特征提取：3段 [Conv2D → BN → SE → MaxPool] ---
    # 通道数 16→32→64 逐段加倍，空间分辨率 128→64→32→16
    for i, filters in enumerate((16, 32, 64), start=1):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                          name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = _se_block(x, name=f"se{i}")            # SE加权后的卷积特征图
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)

    # --- 分类头：全局池化 → Dense64 → Dropout → logits → Softmax ---
    # 注意：各层对象（gap/d1/do/logits_l）先创建为"层对象"而非直接调用，
    # 以便后面 head_model 复用相同的层实例（权重共享），保证 Grad-CAM
    # 用 head_model 计算的梯度与原始 model 的前向完全一致。
    gap = layers.GlobalAveragePooling2D(name="gap")
    d1 = layers.Dense(64, activation="relu", name="fc1")
    do = layers.Dropout(dropout, name="drop")
    logits_l = layers.Dense(n_classes, name="breed_logits")

    z = gap(x)          # (b, 64) 空间维聚合
    z = d1(z)           # (b, 64) 非线性变换
    z = do(z)           # Dropout 正则
    logits = logits_l(z)  # (b, n_classes) 未归一化logits
    out = layers.Softmax(name="breed_prob")(logits)  # (b, n_classes) 概率

    model = Model(inp, out, name="breed_cnn_v2")
    # 改进组超参适配：较大初始学习率（1e-3） + 平台期自动衰减（见make_callbacks）
    # 标签平滑0.05：将one-hot [0,1] 软化为 [0.025, 0.975]，
    # 抑制对训练样本过度自信，缓解小数据过拟合（Szegedy et al. 2016）
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy"])

    # —— 可解释性句柄 ——
    # feat_model: 输入图像 → 输出 "se3" 层特征图 (b, h', w', 64)
    #   Grad-CAM 需要最后一层卷积特征图作为空间定位的载体。
    # head_model: 输入特征图 → 输出 logits (b, n_classes)
    #   复用 gap/d1/logits_l 的权重，使梯度从 logits 反传到特征图，
    #   从而得到各通道对预测类别的重要性权重。
    feat_model = Model(inp, model.get_layer("se3").output, name="breed_v2_feat")
    head_in = Input(shape=model.get_layer("se3").output.shape[1:])
    head_model = Model(head_in, logits_l(d1(gap(head_in))), name="breed_v2_head")
    return model, {"feat_model": feat_model, "head_model": head_model}


# =========================================================
# 1b) 品种识别 v3：MobileNetV2 迁移学习 + 强数据增强
# =========================================================
BREED_V3_INPUT = (160, 160)
_MN_W1 = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_160_no_top.h5"
_MN_W2 = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"


def _find_mobilenet_weights(input_size=(160, 160)):
    """查找本地预训练权重（离线可用），找不到时返回 None。"""
    from pathlib import Path
    name = _MN_W1 if input_size[0] == 160 else _MN_W2
    for cand in (Path.home() / ".keras" / "models" / name,
                 C.ROOT_DIR / "models" / name):
        if cand.exists():
            return str(cand)
    return None


def build_breed_mobilenet(input_size=BREED_V3_INPUT, n_classes=None, dropout=0.3,
                          weights_path=None, name="breed_mobilenet_v3"):
    """品种识别 v3：MobileNetV2 迁移学习，输入约定为 0-255 的原始 RGB。

    与 v2 的关键差异
    ----------------
    | 项目       | v2                        | v3                              |
    |------------|---------------------------|---------------------------------|
    | 主干       | 3层SE-CNN（随机初始化）    | ImageNet 预训练 MobileNetV2     |
    | 输入契约   | 0-255（内部Rescaling）     | 0-255 → [-1,1]（与推理完全一致）|
    | 数据增强   | 翻转/±5%旋转/亮度         | 翻转/旋转/缩放/对比度/亮度       |
    | 正则       | 标签平滑0.05              | 标签平滑0.10 + Dropout          |
    | 推理       | 单视图                    | 多视图 TTA（见 app.py）          |

    返回 (model, base_model)，base_model 供第二阶段解冻微调。
    """
    n_classes = n_classes or len(C.BREED_CLASSES)
    h, w = input_size
    if weights_path is None:
        weights_path = _find_mobilenet_weights(input_size)

    inp = Input(shape=(h, w, 3), name="sheep_image_raw")  # 原始 0-255 RGB
    # ---- 数据增强（仅训练期生效，predict 时自动关闭） ----
    x = layers.RandomFlip("horizontal", name="aug_flip")(inp)
    x = layers.RandomRotation(0.05, fill_mode="reflect", name="aug_rot")(x)
    x = layers.RandomZoom(0.08, fill_mode="reflect", name="aug_zoom")(x)
    x = layers.RandomContrast(0.10, name="aug_contrast")(x)
    x = layers.RandomBrightness(0.10, value_range=(0.0, 255.0),
                                name="aug_bright")(x)
    # ---- MobileNetV2 预处理：0-255 → [-1,1] ----
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mn_preprocess")(x)

    base = MobileNetV2(input_shape=(h, w, 3), include_top=False,
                       weights=weights_path, name="mobilenetv2")
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="drop1")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout, name="drop2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="breed_prob")(x)

    model = Model(inp, out, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model, base


def unfreeze_mobilenet(model, base, n_layers=20, lr=5e-5):
    """第二阶段微调：解冻 MobileNet 顶部 n_layers 层，BN 层保持冻结。"""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


# =========================================================
# 2) 行为分析 v2：TCN膨胀因果卷积 + 残差 + 注意力池化
# =========================================================
# 改进目标：在 5 类行为（采食/反刍/站立/卧息/行走）分类任务上提升准确率
#
# 数据流：
#   输入序列 (T, F) = (48, 3) 三轴加速度窗口
#     → Conv1D-32-BN（初始特征提取）
#     → 3×[TCN膨胀因果卷积残差块] (dilation=2,4,8)
#         感受野覆盖：5 + 2×(4×5) = 45步 ≈ 全序列
#     → 注意力打分 → Softmax → 时间步权重 (T,1)
#     → 加权求和（注意力池化）→ (64,)
#     → Dense32 + Dropout → logits (5,) → Softmax → 行为概率
#
# 可解释性输出：attn_model 提取时间步权重分布，
#   供 interp.attention_weights / attention_interpret 分析主导周期与关键时间步。


def _tcn_block(x, filters, dilation, kernel=5, dropout=0.2):
    """膨胀因果卷积残差块（Bai et al., 2018 的基础构件）。

    推理逻辑
    --------
    1. 因果卷积（padding="causal"）：只在时间方向"向左看"，
       卷积输出 t 时刻仅依赖 ≤t 的输入，不泄漏未来信息。
       → 行为识别中，当前时刻行为只能由过去窗口判断，因果性合理。
    2. 膨胀率 dilation：卷积核在时间方向引入间隔空洞，
       感受野 = 1 + (kernel-1) × dilation，随 dilation 指数增长。
       → dilation=2,4,8 使深层块覆盖更长的历史周期（如反刍节律）。
    3. 残差连接（He et al., 2016）：x_out = activation(x + conv_block(x))，
       恒等映射使梯度可短路回传，深层网络不退化。
    4. 双卷积结构：Conv1-BN-ReLU-Dropout → Conv1-BN → Add(残差) → ReLU，
       第一个卷积提取特征，第二个卷积做非线性变换前的线性投影。

    参数
    ----
    x : Keras Tensor, 形状 (batch, T, C_in)
        前一层的时序特征序列。
    filters : int
        输出通道数（即卷积核个数），逐块递增 48→64→64。
    dilation : int
        膨胀率。2→4→8 依次覆盖递增尺度的时间周期。
    kernel : int, default 5
        卷积核大小。5 适合捕捉 3-7 步的局部模式（如一次咀嚼冲击）。
    dropout : float, default 0.2
        SpatialDropout1D 比率。整通道随机置零，比逐点Dropout
        更适合时序数据（保持通道内相关性）。

    返回
    ----
    Keras Tensor, 形状 (batch, T, filters) —— 残差激活后的时序特征。
    """
    r = x  # 残差路径：保存输入以备跳跃连接

    # --- 第一层因果膨胀卷积：特征提取 ---
    x = layers.Conv1D(filters, kernel, padding="causal",
                      dilation_rate=dilation, activation=None)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.SpatialDropout1D(dropout)(x)    # 整通道Dropout，保持时序相关

    # --- 第二层因果膨胀卷积：非线性变换前的线性投影 ---
    x = layers.Conv1D(filters, kernel, padding="causal",
                      dilation_rate=dilation)(x)
    x = layers.BatchNormalization()(x)

    # --- 残差连接：若通道数变化，用1×1卷积投影对齐 ---
    if r.shape[-1] != filters:
        r = layers.Conv1D(filters, 1, padding="same")(r)  # 通道投影对齐

    x = layers.Add()([x, r])                   # 残差相加
    return layers.Activation("relu")(x)         # 残差后激活


@tf.keras.utils.register_keras_serializable(package="qilian")
class AttentionPooling(layers.Layer):
    """注意力池化层：对时间维做加权求和。

    推理逻辑
    --------
    输入两组：
      x : (batch, T, C) — TCN提取的时序特征
      w : (batch, T, 1) — 时间步注意力权重（已由外部Softmax归一化）
    输出：
      pooled : (batch, C) — 各时间步特征按注意力加权的加权和

    与"取最后时刻"或"全局平均池化"的区别
    -----------------------------------
    - 全局平均池化：所有时间步等权，无法突出关键时刻。
    - 取最后时刻：丢弃前面所有信息，若关键线索在中间时段则信息丢失。
    - 注意力池化：模型学习哪些时间步对当前行为判别最关键
      （如采食的咀嚼冲击峰、行走的步态冲击），且权重天然可解释。
    """

    def call(self, inputs):
        """前向计算。

        参数
        ----
        inputs : list [x, w]
            x: (batch, T, C) 时序特征
            w: (batch, T, 1) 注意力权重（已Softmax归一化）

        返回
        ----
        (batch, C) 加权特征向量
        """
        x, w = inputs
        # x * w 广播乘：w 沿通道维广播 → (batch, T, C)
        # axis=1 求和：消去时间维 → (batch, C)
        return tf.reduce_sum(x * w, axis=1)

    def compute_output_shape(self, input_shape):
        """声明输出形状，供 Keras 推断图结构。"""
        return (input_shape[0][0], input_shape[0][-1])


def build_behavior_tcn(seq_len=C.SEQ_LEN, n_features=C.SEQ_FEATURES, dropout=0.2):
    """构建行为分析改进模型（TCN + 注意力池化）。

    与基线 build_behavior_model() 的关键差异
    ---------------------------------------
    | 改进点           | 基线                    | v2                              |
    |------------------|-------------------------|---------------------------------|
    | 序列建模         | Conv1D + BiLSTM         | TCN膨胀因果卷积（dilation=2,4,8)|
    | 感受野           | BiLSTM全序列但梯度长    | 指数增长，覆盖全序列且梯度稳定  |
    | 时间聚合         | 取最后时刻              | 注意力池化（可解释）            |
    | 并行性           | BiLSTM串行计算          | TCN全序列可并行，训练更快        |
    | 可解释性         | 无                      | attn_model 输出时间步权重       |

    参数
    ----
    seq_len : int, default config.SEQ_LEN=48
        输入时间窗口长度。48 步约对应 4.8 秒（10Hz采样）的行为片段。
    n_features : int, default config.SEQ_FEATURES=3
        每步特征维度（x/y/z 三轴加速度）。
    dropout : float, default 0.2
        TCN块内 SpatialDropout1D 比率 + 分类头 Dropout。

    返回
    ----
    (model, aux_dict) 二元组：
      model     : Keras Model, 输入 (48,3) → 输出 (5,) 行为概率
      aux_dict  : {
        "attn_model": Model, 输入序列 → 输出时间步权重 (48,1)
          （供 interp.attention_weights 提取，
           再由 attention_interpret 做 FFT 周期分析与熵计算）
      }

    推理链条
    --------
    膨胀因果卷积使感受野随深度指数增长，覆盖整段48步序列中的
    多尺度周期模式 → 残差连接保证深层网络梯度不退化 →
    注意力池化学习关键时间步软权重，替代"取最后时刻"的信息丢失 →
    时间步权重可直接做FFT提取主导周期，与行为生理节律对照
    （采食咀嚼节律、行走步态周期）→ 注意力熵衡量模型聚焦程度 →
    可解释性验证：注意力权重应聚焦行为特征时间段。
    """
    inp = Input(shape=(seq_len, n_features), name="accel_window")

    # --- 初始特征提取：因果卷积 + BN ---
    x = layers.Conv1D(32, 5, padding="causal", activation="relu")(inp)
    x = layers.BatchNormalization()(x)

    # --- 3 个 TCN 残差块，膨胀率 2→4→8 递增 ---
    # 感受野 ≈ 5 + 2×(2×4) = 21 → 5 + 2×(4×4) = 37 → 5 + 2×(8×4) = 69
    # （超过序列长度48，覆盖全序列）
    for i, (f, d) in enumerate(((48, 2), (64, 4), (64, 8)), start=1):
        x = _tcn_block(x, f, d, dropout=dropout)
    # x 形状: (batch, 48, 64)

    # --- 注意力池化：学习各时间步的重要性权重 ---
    score = layers.Dense(1, name="attn_score")(x)          # (b, 48, 1) 打分
    w = layers.Softmax(axis=1, name="attn_w")(score)        # (b, 48, 1) 归一化权重
    pooled = AttentionPooling(name="attn_pool")([x, w])     # (b, 64) 加权和

    # --- 分类头 ---
    h = layers.Dense(32, activation="relu")(pooled)
    h = layers.Dropout(dropout)(h)
    logits = layers.Dense(len(C.BEHAVIOR_CLASSES), name="behavior_logits")(h)
    out = layers.Softmax(name="behavior_prob")(logits)

    model = Model(inp, out, name="behavior_tcn_v2")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # 可解释性句柄：输入序列 → 输出时间步注意力权重 (48, 1)
    attn_model = Model(inp, w, name="behavior_v2_attn")
    return model, {"attn_model": attn_model}


# =========================================================
# 3) 表格回归 v2：残差MLP（体尺 / 产奶 / 育种共用）
# =========================================================
# 改进目标：在 3 个回归任务上降低 MAE、提升 R²
#   - 体尺参数估计：输入(日增重, 胎次) → 输出 10 项体尺
#   - 产奶综合评分：输入(产量, 乳脂率, 乳蛋白率) → 输出综合评分
#   - 育种指数估计：输入(日增重 + 10 体尺) → 输出育种指数
#
# 数据流：
#   输入向量 (n_in,) — 已标准化的表格特征
#     → Dense96-BN-Dropout（初始投影）
#     → 2×[Dense96-BN-Dropout-Dense96 + 残差]（残差块深而不退化）
#     → Dense(n_out)（回归输出）
#
# 可解释性输出：本函数无句柄输出（表格模型直接用
#   interp.permutation_importance 在外层做特征置换分析）


def build_tabular_resmlp(n_in, n_out=1, units=96, dropout=0.2, name="res_mlp"):
    """构建表格回归残差MLP（He et al., 2016 的全连接变体）。

    与基线模型的差异
    ----------------
    | 改进点       | 基线浅层MLP           | v2 残差MLP                  |
    |--------------|-----------------------|------------------------------|
    | 深度         | 2-3层                 | 1+2×3=7层（含残差块内层）   |
    | 残差连接     | 无                    | 每块内有 Add(x, h)          |
    | 正则化       | 无/弱                 | BN + Dropout 双重正则       |
    | 优化策略     | 固定学习率2e-4        | 1e-3 + 早停 + 平台期衰减     |

    参数
    ----
    n_in : int
        输入特征维度。体尺=2(日增重,胎次)，产奶=3(产量,乳脂率,乳蛋白率)，
        育种=1+10=11(日增重+10体尺)。
    n_out : int, default 1
        输出维度。体尺=10(多输出)，产奶=1，育种=1。
    units : int, default 96
        隐藏层宽度。96 在小样本(≤100行)上平衡容量与泛化。
    dropout : float, default 0.2
        Dropout 比率。BN+Dropout 双重正则，缓解小数据过拟合。
    name : str, default "res_mlp"
        模型名称（需ASCII，避免Keras层名冲突）。

    返回
    ----
    Keras Model, 输入 (n_in,) → 输出 (n_out,) 回归值

    残差块结构详解
    ---------------
    每个残差块：
      x → Dense(units, relu) → BN → Dropout → Dense(units) → 与 x 相加 → ReLU

    残差连接的作用：
      h = F(x) + x，其中 F(x) 学习残差映射而非直接映射。
      理论上学习 F(x)→0 比学习 H(x)→x 更容易（He et al. 2016），
      因此深层网络可逐层恒等映射退化，不会比浅层更差。

    推理链条
    --------
    残差块加深网络容量 → BN 稳定各层输入分布、加速收敛 →
    Dropout 抑制过拟合 → 早停在验证集不再改善时回滚最优权重 →
    学习率衰减在平台期跳出局部次优 →
    可解释性验证：置换重要性打乱特征后误差上升量排序，
    与畜牧学知识对照（如胸围对育种指数的主导作用）。
    """
    inp = Input(shape=(n_in,), name="tabular_features")

    # --- 初始投影层：将输入投影到隐藏空间 ---
    x = layers.Dense(units, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    # --- 2 个残差块：深而不退化 ---
    for i in range(2):
        # 残差分支：Dense-BN-Dropout-Dense-BN
        h = layers.Dense(units, activation="relu")(x)
        h = layers.BatchNormalization()(h)
        h = layers.Dropout(dropout)(h)
        h = layers.Dense(units)(h)            # 无激活，做线性投影后相加
        # 残差相加：x + h，再激活
        x = layers.Add(name=f"res_block{i + 1}")([x, h])
        x = layers.Activation("relu")(x)

    # --- 回归输出层 ---
    out = layers.Dense(n_out, name="output")(x)
    model = Model(inp, out, name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="mse", metrics=["mae"])
    return model


# =========================================================
# 改进组训练回调：早停 + 平台期学习率衰减
# =========================================================
# 这两个回调是改进方法的一部分（非独立超参），用于：
#   - 防止小数据集上训练到后期过拟合（EarlyStopping）
#   - 在损失进入平台期后跳出次优收敛（ReduceLROnPlateau）
# 它们与基线"固定轮数+固定学习率"形成对比。


def make_callbacks(epochs):
    """构建改进组训练回调列表。

    参数
    ----
    epochs : int
        最大训练轮数。patience 参数据此自适应缩放：
        - EarlyStopping patience = max(4, epochs//3)
        - ReduceLROnPlateau patience = max(2, epochs//6)

    返回
    ----
    list[tf.keras.callbacks.Callback]，包含两个回调：

    1. EarlyStopping（早停）
       - 监控 val_loss，连续 patience 轮不再下降则停止训练。
       - restore_best_weights=True：停止后回滚到验证集最优的权重，
         而非最后轮的权重（后者可能已过拟合）。
       - 推理逻辑：小数据集训练后期易过拟合，验证损失先降后升；
         早停在拐点停止，自动选取泛化最优点。

    2. ReduceLROnPlateau（平台期学习率衰减）
       - 监控 val_loss，连续 patience 轮无改善则学习率 ×factor。
       - factor=0.5：每次减半；min_lr=1e-5 防止衰减到 0。
       - 推理逻辑：损失平台期常因学习率过大无法精细优化；
         降低学习率使模型在损失曲面的浅谷中更精细搜索，跳出次优。
    """
    return [
        # 验证损失不再下降则回滚到最优权重（防止过拟合）
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=max(4, epochs // 3),
            restore_best_weights=True, verbose=1),
        # 验证损失进入平台期则学习率减半（跳出次优收敛）
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=max(2, epochs // 6), min_lr=1e-5, verbose=1),
    ]
