# -*- coding: utf-8 -*-
"""
祁小羊 · 智能体 —— 模型可解释性模块
=========================================================
为改进算法提供三类可解释性证据，支撑"完整推理链条"：

1) Grad-CAM（品种识别CNN）
   原理：对目标类别得分求最后一层卷积特征图的梯度，梯度经通道维
   全局平均得到各通道重要性权重，加权重构特征图并ReLU即得热力图。
   解读：热力图高亮区即模型判别的"关注区域"，应落在羊只躯干/头部
   等品种特征部位（毛色、体形轮廓），否则说明模型依赖了背景捷径。

2) 时间注意力（行为TCN）
   原理：注意力池化输出的时间步权重 w_t 直接反映模型对48步加速度
   窗口中各时刻的重视程度。
   解读：对 w_t 做FFT取主导周期，可与行为的生理节律对照（如采食
   咀嚼节律、行走步态周期）；注意力熵低说明模型聚焦少数关键时间步。

3) 置换重要性（表格回归：体尺/产奶/育种）
   原理：随机打乱第 j 个特征在测试集中的取值，度量误差上升量
   ΔErr_j = Err(打乱后) - Err(原始)；ΔErr_j 越大特征贡献越大。
   解读：给出特征贡献排序，例如乳脂率对综合评分、胸围对育种指数
   的主导作用，可直接与畜牧学知识相互印证。
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # Windows: TF 必须先于 numpy/sklearn 导入
import numpy as np

try:
    from PIL import Image
    _PIL_OK = True
except Exception:  # noqa: BLE001
    _PIL_OK = False

from sklearn.metrics import accuracy_score  # noqa: E402


# =========================================================
# 1) Grad-CAM（品种识别）
# =========================================================
def gradcam_cam(feat_model, head_model, img):
    """计算单张图像的Grad-CAM热力图。
    返回 (cam: h×w 归一化热力图, cls: 预测类别ID)"""
    x = tf.convert_to_tensor(np.asarray(img, np.float32)[None, ...])
    with tf.GradientTape() as tape:
        conv = feat_model(x)                     # (1,h,w,c) 最后卷积特征图
        tape.watch(conv)
        scores = head_model(conv)                # (1,n) 类别logits
        cls = tf.argmax(scores[0])
        score = scores[:, cls]
    grads = tape.gradient(score, conv)           # 得分对特征图的梯度
    weights = tf.reduce_mean(grads, axis=(0, 1))  # 通道重要性 (c,)
    cam = tf.reduce_sum(tf.nn.relu(conv[0]) * weights, axis=-1)
    cam = cam.numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, int(cls)


def gradcam_summary(cam):
    """热力图的数值化解读：关注区域中心位置 + 高亮区覆盖率"""
    h, w = cam.shape
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    total = cam.sum() + 1e-9
    cy, cx = float((cam * ys).sum() / total / h), float((cam * xs).sum() / total / w)
    mask = cam > 0.5 * cam.max()
    return {"center_row_ratio": round(cy, 3), "center_col_ratio": round(cx, 3),
            "hot_area_ratio": round(float(mask.mean()), 3)}


def save_gradcam_overlay(feat_model, head_model, img, out_path, alpha=0.35):
    """生成Grad-CAM红色热力图叠加原图的可视化PNG"""
    cam, cls = gradcam_cam(feat_model, head_model, img)
    if not _PIL_OK:
        return cls, None
    base = np.asarray(img)
    if base.max() <= 1.5:
        base = (base * 255).astype(np.uint8)
    base = base.astype(np.uint8)
    h, w = cam.shape
    heat = np.zeros((h, w, 3), np.uint8)
    heat[..., 0] = (np.clip(cam, 0, 1) * 255).astype(np.uint8)  # 红色通道
    heat_img = Image.fromarray(heat).resize((base.shape[1], base.shape[0]))
    blend = (base * (1 - alpha) + np.asarray(heat_img) * alpha).astype(np.uint8)
    Image.fromarray(blend).save(str(out_path))
    return cls, str(out_path)


# =========================================================
# 2) 时间注意力（行为TCN）
# =========================================================
def attention_weights(attn_model, x):
    """单条序列的时间步注意力权重 (t,)，归一化"""
    w = attn_model.predict(x[None], verbose=0)[0, :, 0]
    return w / (w.sum() + 1e-9)


def attention_interpret(w):
    """解读注意力分布：主导周期（FFT）+ 关键时间步 + 注意力熵"""
    w = np.asarray(w, np.float64)
    spec = np.abs(np.fft.rfft(w - w.mean()))
    period = None
    if len(spec) >= 3:
        k = int(np.argmax(spec[1:])) + 1          # 忽略直流分量
        period = round(len(w) / k, 2) if k > 0 else None
    top3 = np.argsort(w)[-3:][::-1].tolist()
    entropy = float(-(w * np.log(w + 1e-9)).sum())
    max_entropy = float(np.log(len(w)))           # 均匀分布的熵（上限）
    return {"dominant_period_steps": period,
            "top3_timesteps": top3,
            "attention_entropy": round(entropy, 3),
            "entropy_ratio": round(entropy / (max_entropy + 1e-9), 3)}
    # entropy_ratio 越小 → 注意力越集中 → 可解释性越强


# =========================================================
# 3) 置换重要性（表格回归 / 分类通用）
# =========================================================
def permutation_importance(model, X, y=None, kind="reg", n_repeats=4,
                           seed=42, feature_names=None):
    """逐特征打乱→误差上升量作为重要性。返回含排序的结果字典。
    kind="reg": 误差=MAE（多输出摊平）；kind="cls": 误差=1-accuracy"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    if kind == "cls":
        base_acc = accuracy_score(y, np.argmax(model.predict(X, verbose=0), axis=1))
        def delta(Xp):
            acc = accuracy_score(y, np.argmax(model.predict(Xp, verbose=0), axis=1))
            return base_acc - acc                # 准确率下降越多越重要
        base_err = 1.0 - base_acc
    else:
        y = np.asarray(y, np.float32)
        base_err = float(np.mean(np.abs(model.predict(X, verbose=0) - y)))
        def delta(Xp):
            return float(np.mean(np.abs(model.predict(Xp, verbose=0) - y))) - base_err

    imps, names = [], (feature_names or [f"f{j}" for j in range(X.shape[1])])
    for j in range(X.shape[1]):
        ds = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            ds.append(delta(Xp))
        imps.append(float(np.mean(ds)))

    order = np.argsort(imps)[::-1]
    return {"base_error": round(base_err, 4),
            "importances": {n: round(i, 5) for n, i in zip(names, imps)},
            "ranking": [{"feature": names[i], "importance": round(imps[i], 5)}
                        for i in order]}
