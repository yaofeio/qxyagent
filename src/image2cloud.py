# -*- coding: utf-8 -*-
"""
图像 → 无皮毛解剖结构点云（image2cloud）
=========================================================
依据白藏羊肢体结构数据集：上传 RGB 照片即可一键生成"去除毛被"状态的
三维结构点云，高度还原羊角、躯干骨骼体态与四肢（大腿/小腿/蹄）等
无毛状态下的身体结构特征。

技术路线：
  1) 前景分割   —— 白色毛被种子 + GrabCut（掩码初始化），用于照片体尺测量
  2) 体尺驱动   —— 侧视轮廓实测体高/体长比、前视校正胸宽，驱动整体比例
  3) 解剖建模   —— 躯干按解剖站线（背线/腹线/半宽/超椭圆截面）放样，
                   与颈、头、吻、耳、螺旋卷角、四肢骨链、蹄平滑并集成
                   单一连续体表，再叠加脊柱棘突脊与体侧肋弧；无毛肤色分区
  4) 泼溅渲染   —— Z-Buffer + 兰伯特光照，自适应半径保证表面致密
"""
import io
from pathlib import Path

import numpy as np
import cv2
from PIL import Image


# =========================================================
# 1) 羊只前景分割（毛被种子 + GrabCut 掩码初始化）
# =========================================================
def _focus_map(img_bgr):
    """局部清晰度图（归一化）：羊体对焦清晰、背景虚化，用于剔除背景误入掩码。"""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    e = np.sqrt(np.maximum(cv2.boxFilter(lap * lap, -1, (15, 15)), 0))
    return e / (float(np.percentile(e, 95)) + 1e-6)


def segment_sheep(img_bgr):
    """分割羊只前景，返回 uint8 掩码(0/255)。

    初始化按优先级分三条路线：
      · 路线 0：YOLO12-seg 自蒸馏模型（models/yolo/sheep-seg.pt，由 GrabCut
        自动标注白藏羊数据集微调而来）直接给出羊体掩码，再以 GrabCut 边缘精修；
        模型缺失、推理失败或未检出时返回 None，自动回退后续路线；
      · 路线 A：白藏羊（画面中心高亮低饱和毛被）→ 毛被种子做 GrabCut 掩码初始化，
        能可靠排除与羊体相邻的草垛、围栏等同色系背景；
      · 路线 B：其他毛色/复杂场景 → 中心矩形初始化（养殖拍照时羊通常居中）。
    迭代后做清晰度净化与形态学清理，并按最大连通域裁剪。
    """
    h, w = img_bgr.shape[:2]
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)

    # 路线 0：YOLO12-seg 自蒸馏模型 + GrabCut 边缘精修（模型缺失时返回 None）
    fg = _yolo_grabcut(img_bgr, bgd, fgd)

    # 路线 A：毛被种子 + 掩码初始化 GrabCut
    seed = _fleece_seed(img_bgr) if fg is None else None
    if seed is not None:
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        b = max(3, int(min(h, w) * 0.03))
        gc[:b, :] = gc[-b:, :] = cv2.GC_BGD
        gc[:, :b] = gc[:, -b:] = cv2.GC_BGD
        gc[cv2.erode(seed, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
        gc[_fill_holes(seed) > 0] = cv2.GC_PR_FGD      # 毛被内部阴影/腿脚由 GMM 补齐
        try:
            cv2.grabCut(img_bgr, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
            fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            fg = seed

    # 路线 B：中心矩形初始化
    if fg is None or fg.sum() < 0.03 * 255 * h * w:
        mask = np.zeros((h, w), np.uint8)
        m = 0.19  # 矩形边距比例 → 中心 62%
        rect = (int(w * m), int(h * m), int(w * (1 - 2 * m)), int(h * (1 - 2 * m)))
        try:
            cv2.grabCut(img_bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                          255, 0).astype(np.uint8)
        except cv2.error:
            fg = np.zeros((h, w), np.uint8)

    if fg.sum() < 0.03 * 255 * h * w:  # 分割失败兜底：中心椭圆
        fg = np.zeros((h, w), np.uint8)
        cv2.ellipse(fg, (w // 2, h // 2), (int(w * 0.31), int(h * 0.31)), 0, 0, 360, 255, -1)

    # 清晰度净化：羊体清晰、背景虚化，剔除明显失焦的误入区域（草垛/围栏等）
    if fg.any():
        f = _focus_map(img_bgr)
        thr = 0.45 * float(np.median(f[fg > 0]))
        weak = (fg > 0) & (f < thr)
        if weak.sum() > 0.12 * max((fg > 0).sum(), 1):      # 仅大面积虚化误入才裁剪
            fg[weak] = 0

    # 形态学清理：开运算去碎点 + 闭运算补洞，再保留主体与其下肢
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    fg = _trim_ground_shadow(img_bgr, fg)
    fg = _keep_sheep_parts(img_bgr, fg)
    fg = _bridge_legs(fg)
    return _fill_holes(fg)                      # 填内部孔洞，得到实心羊体轮廓


def _bridge_legs(fg):
    """在下部（腿）区域做竖向闭运算，把腿与躯干之间的竖向断口连上。

    白毛细腿与大块毛被在照片里亮度接近，分割常在两者之间留下一道几十像素
    的竖向断口。腿是竖直结构，按列做竖向闭运算即可在"上方有躯干、下方有腿"
    的列上把断口补齐，同时不会在水平方向牵连其它区域。
    """
    h, w = fg.shape
    ys, _ = np.nonzero(fg > 0)
    if ys.size < 200:
        return fg
    y0 = int(ys.min() + 0.45 * (ys.max() - ys.min()))
    gap = max(12, int(0.09 * h))
    out = fg.copy()
    sub = fg[y0:]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap))
    out[y0:] = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k)
    return out


def _trim_ground_shadow(img_bgr, fg):
    """剔除蹄底以下的地面阴影与草茬。

    自下而上找到第一行"仍然明亮"的前景行（羊蹄底面），其下方的暗区就是投在
    地面的阴影。只按行截断，不动蹄底以上的任何内容——下部毛被本身处在羊体
    的阴影里（实测亮度中位数只有 0.58~0.62），若按亮度逐像素剔除会把腹部
    毛被一起删掉，剪影因此上宽下窄、重建体形失真。找不到明亮行（深色毛被、
    逆光）时不做处理。
    """
    h, w = fg.shape
    ys, _ = np.nonzero(fg > 0)
    if ys.size < 200:
        return fg
    top, bot = int(ys.min()), int(ys.max())
    V = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32) / 255.0
    y_hoof = None
    for r in range(bot, top - 1, -1):
        row = fg[r] > 0
        if row.sum() >= 8 and float(np.median(V[r][row])) >= 0.72:
            y_hoof = r
            break
    if y_hoof is None or y_hoof >= bot:
        return fg
    out = fg.copy()
    out[y_hoof + 1:bot + 1] = 0
    return out


def _keep_sheep_parts(img_bgr, fg):
    """保留主体与其下肢，丢弃零散碎点。

    白毛细腿常与毛被断开成独立连通域；若只留最大连通域，整条腿会丢失，
    包围盒底边上移到腹部 → 体高定标偏小、重建体长虚增、站姿失真。
    这里保留最大连通域，并对"位于主体水平范围内、向下延伸、竖向细长"
    的连通域（腿）沿其上方窄带用照片同色亮区补齐后接回主体；地面亮石等
    横向块状亮斑因不满足细长条件被丢弃。
    """
    h, w = fg.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return fg
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    core = (lab == main)
    x0m = stats[main, cv2.CC_STAT_LEFT]
    x1m = x0m + stats[main, cv2.CC_STAT_WIDTH]
    y1m = stats[main, cv2.CC_STAT_TOP] + stats[main, cv2.CC_STAT_HEIGHT]

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    V = hsv[:, :, 2].astype(np.float32) / 255.0
    light = (S < 0.32) & (V > 0.70)          # 白毛细腿：高亮、低饱和

    keep = core.copy()
    lim = max(0.0012 * h * w, 24)
    for i in range(1, n):
        if i == main:
            continue
        x, y, wc, hc, area = [int(v) for v in stats[i]]
        if area < lim:
            continue
        if hc < 1.15 * wc:                    # 腿是竖向细长结构
            continue
        if y + hc < y1m + 0.02 * h:           # 必须低于主体下缘
            continue
        if x + wc < x0m or x > x1m:           # 必须落在主体水平范围内
            continue
        if wc > 0.3 * (x1m - x0m):
            continue
        comp = (lab == i)
        cols = core[:, max(x, 0):x + wc].any(axis=1)
        if not cols.any():
            continue
        ytop = int(np.nonzero(cols)[0].max())
        # 腿与主体之间的窄带：只并入与腿同色且连通的亮区，避免并入地面亮石
        band = np.zeros((h, w), bool)
        band[max(ytop - 1, 0):y + hc, max(x - 2, 0):x + wc + 2] = True
        cand = (band & (light | comp)).astype(np.uint8)
        _nb, lb = cv2.connectedComponents(cand, 8)
        ids = np.unique(lb[comp & (lb > 0)])
        ids = ids[ids > 0]
        if ids.size:
            keep |= np.isin(lb, ids)
        else:
            keep |= comp
        # 大腿被前方毛被遮挡时，侧视照片里腿与主体之间是一段空白。腿是竖直
        # 结构，按列把"主体下缘 → 该腿实测顶端"的同列间隙补齐（宽度不超出
        # 该腿自身的实测像素宽度），使四肢与躯干连通，不凭空改变腿的粗细。
        for c in range(max(x, 0), min(x + wc, w)):
            cc = np.nonzero(core[:, c])[0]
            cl = np.nonzero(comp[:, c])[0]
            if cc.size and cl.size:
                ya, yb = int(cc.max()), int(cl.min())
                if 0 < yb - ya <= 0.30 * h:
                    keep[ya:yb, c] = True
    return np.where(keep, 255, 0).astype(np.uint8)


def _fill_holes(mask, max_frac=0.012):
    """填充掩码内部的小孔洞（毛被阴影、局部暗斑），保留大孔洞。

    大孔洞是照片里真实存在的镂空——两前腿之间的空隙、羊角卷曲与头部之间
    的空隙。把它们当成实心填掉会让多视角重建把四肢糊成一整块、把羊角糊成
    一块板，因此只填充面积不超过 max_frac × 图像面积 的孔洞。
    """
    h, w = mask.shape
    ff = mask.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    if not holes.any():
        return mask
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, 8)
    out = mask.copy()
    lim = max_frac * mask.size
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] <= lim:
            out[lab == i] = 255
    return out


def _fleece_seed(img_bgr):
    """白色毛被种子：高亮 + 低饱和的最大连通域；非白毛场景返回 None"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    V = hsv[:, :, 2].astype(np.float32) / 255.0
    h, w = S.shape
    seed = ((V > 0.60) & (S < 0.30)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, k, iterations=1)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(seed, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 0.02 * h * w:
        return None
    return np.where(lab == i, 255, 0).astype(np.uint8)


# ---------------------------------------------------------
# YOLO12-seg 自蒸馏分割模型（路线 0）
# ---------------------------------------------------------
_YOLO_SEG = {"tried": False, "model": None}


def _yolo_seg_model():
    """懒加载 YOLO12-seg 微调模型（models/yolo/sheep-seg.pt，进程内缓存）。

    模型文件缺失或加载失败时返回 None（分割流程自动回退 GrabCut 路线）。
    """
    if not _YOLO_SEG["tried"]:
        _YOLO_SEG["tried"] = True
        w = Path(__file__).resolve().parent.parent / "models" / "yolo" / "sheep-seg.pt"
        if w.exists():
            try:
                from ultralytics import YOLO
                _YOLO_SEG["model"] = YOLO(str(w))
            except Exception:
                _YOLO_SEG["model"] = None
    return _YOLO_SEG["model"]


def _yolo_grabcut(img_bgr, bgd, fgd, conf=0.35):
    """YOLO12-seg 羊体分割 + GrabCut 边缘精修，返回 uint8 掩码(0/255)。

    YOLO 实例掩码给出可靠的羊体区域（对白藏羊域内样本经自蒸馏微调），
    再以其为 GrabCut 掩码初始化：掩码腐蚀区为确定前景、掩码其余为可能
    前景、图像边缘为确定背景，由 GMM 对边界做像素级细化。
    模型缺失/推理失败/未检出/掩码过小时返回 None。
    """
    model = _yolo_seg_model()
    if model is None:
        return None
    h, w = img_bgr.shape[:2]
    try:
        res = model.predict(img_bgr, conf=conf, verbose=False)[0]
    except Exception:
        return None
    if res.masks is None or len(res.masks) == 0:
        return None
    i = int(np.argmax(res.boxes.conf.cpu().numpy()))
    m = res.masks.data[i].cpu().numpy()
    ym = (cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255
    if ym.sum() < 0.03 * 255 * h * w:
        return None
    # GrabCut 边缘精修（YOLO 掩码初始化）
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[ym > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(ym, np.ones((7, 7), np.uint8)) > 0] = cv2.GC_FGD
    b = max(3, int(min(h, w) * 0.02))
    gc[:b, :] = gc[-b:, :] = cv2.GC_BGD
    gc[:, :b] = gc[:, -b:] = cv2.GC_BGD
    try:
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # GrabCut 的 GMM 初始化带随机性，偶尔会把细长的腿/蹄判成背景：
        # 贪心保留 YOLO 掩码腐蚀后的核心区域，保证四肢与蹄不会被切断
        core = cv2.erode(ym, np.ones((5, 5), np.uint8))
        fg = np.bitwise_or(fg, core)
        if fg.sum() < 0.03 * 255 * h * w:
            fg = ym
    except cv2.error:
        fg = ym
    return fg


# =========================================================
# 1.5) 上传照片自动修正（符合多视角采集图像标准）
# =========================================================
def auto_correct(img_bgr, kind="side", target_ratio=4 / 3, max_dim=1280):
    """对上传照片做标准化修正，使其满足各视角采集要求。

    修正项（按需触发，未触发不改动原图）
    ------------------------------------
    1. 尺寸标准化   —— 最长边超过 max_dim 时等比缩小（保证分割/膨胀速度与一致性）
    2. 白平衡       —— 灰度世界法，通道均值偏差 >6% 时校正（纠正现场灯光偏色）
    3. 光照均衡     —— LAB 空间 CLAHE，光照过暗/不均时增强（逆光、阴影场景）
    4. 主体居中裁剪 —— 分割掩码包围盒 + 60% 边距，裁剪至 4:3 标准画幅且主体居中

    不做旋转矫正：正交转台重建以图像水平/垂直为世界轴，按掩码主轴强行旋转
    会把原本水平的羊体转歪、把地面带进前景，是重建失真的主要来源。

    返回 (修正后图像, 已应用修正项列表, 自然色图像, 前景掩码)

    自然色图像只做了几何类修正（尺寸/裁剪），保留原始色彩，
    供纹理投影使用——白平衡与 CLAHE 会改变毛色、放大局部对比，
    直接用于纹理会产生偏色与色斑。
    """
    applied = []
    img = img_bgr

    # 1) 尺寸标准化
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        r = max_dim / max(h, w)
        img = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
        applied.append("尺寸标准化")
        h, w = img.shape[:2]

    nat = img.copy()                              # 几何修正同步作用于自然色副本

    # 2. 白平衡（灰度世界）
    b, g, r_ = cv2.split(img.astype(np.float32))
    mb, mg, mr = b.mean() + 1e-6, g.mean() + 1e-6, r_.mean() + 1e-6
    mgray = (mb + mg + mr) / 3
    if max(abs(mb - mgray), abs(mg - mgray), abs(mr - mgray)) / mgray > 0.06:
        img = np.clip(cv2.merge([b * mgray / mb, g * mgray / mg,
                                 r_ * mgray / mr]), 0, 255).astype(np.uint8)
        applied.append("白平衡校正")

    # 3) 光照均衡（CLAHE 作用于 L 通道；光照偏暗或对比不足时触发）
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if l_ch.mean() < 110 or l_ch.std() < 38:
        l2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        img = cv2.cvtColor(cv2.merge([l2, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        applied.append("光照均衡")

    # 4) 主体居中裁剪（掩码包围盒 + 60% 边距 → 4:3 画幅）
    mask = segment_sheep(img)
    ys, xs = np.where(mask > 0)
    if len(xs) > 100:
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        bw, bh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        win_w = int(bw * 1.6)
        win_h = int(win_w / target_ratio)
        if win_h < bh * 1.6:
            win_h = int(bh * 1.6)
            win_w = int(win_h * target_ratio)
        H, W = img.shape[:2]
        xa = min(max(0, cx - win_w // 2), max(0, W - win_w))
        ya = min(max(0, cy - win_h // 2), max(0, H - win_h))
        xb, yb = min(W, xa + win_w), min(H, ya + win_h)
        if (xb - xa) > 60 and (yb - ya) > 60 and (xa > 2 or ya > 2 or xb < W - 2 or yb < H - 2):
            img = img[ya:yb, xa:xb]
            nat = nat[ya:yb, xa:xb]
            mask = mask[ya:yb, xa:xb]
            applied.append("主体居中裁剪")

    return img, applied, nat, mask


# =========================================================
# 2) 无皮毛解剖结构建模（白藏羊肢体结构 · SDF 隐式曲面）
#    躯干/颈/头/吻/耳/卷角/四肢/蹄 以平滑并集融合为单一连续体表，
#    再叠加脊柱棘突脊、体侧肋弧等骨骼标志起伏
# =========================================================
# 躯干站线：(y/L, 背线 z/H, 腹线 z/H, 半宽 x/H, 超椭圆截面指数)
# 取自白藏羊体躯解剖：臀高背平、胸深腹缓、腰腹上收（tuck）；
# 高截面指数（2.3~2.6）使腰臀部体侧平直、背线平缓，消除浑圆感。
_BODY_STATIONS = np.array([
    (-0.362, 0.822, 0.748, 0.030, 2.00),   # 尾根后缘
    (-0.335, 0.895, 0.652, 0.112, 2.30),   # 臀（侧平）
    (-0.285, 0.945, 0.572, 0.155, 2.50),   # 髋（侧平背平）
    (-0.210, 0.952, 0.524, 0.184, 2.40),   # 腰
    (-0.110, 0.955, 0.496, 0.194, 2.35),   # 背
    (0.000, 0.950, 0.472, 0.202, 2.30),    # 胴（最宽最深）
    (0.100, 0.948, 0.470, 0.197, 2.30),    # 胸围
    (0.175, 0.941, 0.484, 0.176, 2.20),    # 肩
    (0.230, 0.930, 0.524, 0.138, 2.05),    # 鬐甲
    (0.270, 0.905, 0.584, 0.097, 2.00),    # 胸前
    (0.300, 0.868, 0.664, 0.042, 2.00),    # 颈前
], np.float64)


def _body_profile(L, H):
    """躯干站线 → 沿体轴的三次保形插值（PCHIP 不过冲，背线/腹线光滑无折棱）。

    返回 (ys, [zt, zb, rx, ex])：ys 为站线的 y 坐标，其余为插值器（输出为
    站线原单位：背腹线与半宽以 H 为单位，截面指数为无量纲）。
    """
    from scipy.interpolate import PchipInterpolator
    ys = _BODY_STATIONS[:, 0] * L
    itp = [PchipInterpolator(ys, _BODY_STATIONS[:, i]) for i in range(1, 5)]
    return ys, itp


def _anatomy_prims(L, H, W):
    """无皮毛解剖结构参数集（米；x 横向、y 头向、z 竖直、地面 z=0）。

    L 体长、H 全高、W 胸宽，均来自照片实测体尺。
    返回 (primitives, horn_axis)：
      primitives = [(kind, params, blend_k)]，kind='body'（躯干截面场）、
                   'ell'(中心+三轴半径) 或 'cone'(起点/终点+两端半径)；
      horn_axis  = [(nodes(N,3), radii(N,))]，供角部材质判定。
    """
    prims = []
    ws = W / (0.40 * H)                 # 胸宽校正系数（默认 0.40H）

    def ell(c, r, k):
        prims.append(('ell', (c, r), k))

    def cone(a, b, ra, rb, k):
        prims.append(('cone', (a, b, ra, rb), k))

    # ---- 躯干：由站线生成的截面参数场（在 _anatomical_cloud 中求 SDF）----
    prims.append(('body', None, 0.018 * H))

    # ---- 胸前 / 胸垂（胸骨前端前突，肩前饱满）----
    ell((0.0, 0.190 * L, 0.520 * H),
        (0.145 * H * ws, 0.070 * L, 0.072 * H), 0.055 * H)

    # ---- 颈（短粗，与鬐甲相接；喉侧收细以突出头部轮廓）----
    cone((0.0, 0.195 * L, 0.760 * H), (0.0, 0.320 * L, 0.852 * H),
         0.115 * H, 0.072 * H, 0.045 * H)

    # ---- 头 / 吻 / 下颌 / 鼻端（口鼻短而宽，羊头而非鹿头）----
    ell((0.0, 0.396 * L, 0.892 * H),
        (0.086 * H, 0.090 * L, 0.086 * H), 0.026 * H)
    cone((0.0, 0.432 * L, 0.882 * H), (0.0, 0.522 * L, 0.840 * H),
         0.050 * H, 0.027 * H, 0.018 * H)
    ell((0.0, 0.446 * L, 0.828 * H),
        (0.046 * H, 0.066 * L, 0.033 * H), 0.018 * H)
    ell((0.0, 0.526 * L, 0.836 * H),
        (0.027 * H, 0.017 * L, 0.022 * H), 0.012 * H)
    # 眼窝外侧眶突（无毛后眶缘明显）
    for sg in (-1, 1):
        ell((sg * 0.074 * H, 0.424 * L, 0.906 * H),
            (0.026 * H, 0.028 * L, 0.024 * H), 0.012 * H)

    # ---- 额顶（角基座）----
    ell((0.0, 0.368 * L, 0.940 * H),
        (0.056 * H, 0.046 * L, 0.026 * H), 0.014 * H)

    # ---- 耳 ×2（侧向扁薄、略下垂，两段渐细，避免圆饼感）----
    for sg in (-1, 1):
        ell((sg * 0.100 * H, 0.372 * L, 0.872 * H),
            (0.046 * H, 0.028 * L, 0.018 * H), 0.012 * H)
        ell((sg * 0.146 * H, 0.352 * L, 0.846 * H),
            (0.034 * H, 0.022 * L, 0.014 * H), 0.010 * H)

    # ---- 螺旋卷角 ×2（颅顶起→后→外下→前，对数螺旋展开，带横向环棱）----
    horn_axis = []
    for sg in (-1, 1):
        s = np.linspace(0.0, 1.0, 18)
        ang = np.radians(100.0 + 255.0 * s)
        rho = 0.050 * H + 0.048 * H * s            # 螺旋半径随卷曲展开而增大
        nodes = np.stack([sg * (0.046 * H + 0.056 * H * s ** 0.85),
                          0.360 * L + rho * np.cos(ang),
                          0.900 * H + rho * np.sin(ang)], 1)
        # 环棱：管径沿程做 9 道明显起伏，呈真实角鞘的横环
        rad = 0.036 * H * (1.0 - 0.66 * s) \
            * (1.0 + 0.15 * np.sin(2 * np.pi * 9.0 * s))
        for i in range(len(s) - 1):
            cone(nodes[i], nodes[i + 1], rad[i], rad[i + 1], 0.005 * H)
        horn_axis.append((nodes, rad))

    # ---- 四肢：肩/髋→肘/膝→腕/飞节→球节→系→蹄，上端嵌合并入躯干 ----
    def limb(nodes, k_up):
        for i in range(len(nodes) - 1):
            xa, ya, za, ra = nodes[i]
            xb, yb, zb, rb = nodes[i + 1]
            cone((xa, ya, za), (xb, yb, zb), ra, rb,
                 k_up if i == 0 else 0.010 * H)
        x, y, z, r = nodes[-1]
        ell((x, y, z), (r * 1.22, r * 1.28, r * 1.16), 0.006 * H)      # 球节
        cone((x, y + 0.002 * L, z), (x, y + 0.012 * L, 0.042 * H),
             r * 0.98, 0.024 * H, 0.007 * H)                          # 系部
        cone((x, y + 0.014 * L, 0.042 * H), (x, y + 0.020 * L, 0.0),
             0.028 * H, 0.034 * H, 0.005 * H)                         # 蹄

    for sg in (-1, 1):
        # 前肢：肩—肘—前臂—腕—球节（前臂近圆柱，腕下骤收为细管骨）
        limb([(sg * 0.105 * H * ws, 0.205 * L, 0.640 * H, 0.068 * H),
              (sg * 0.108 * H * ws, 0.192 * L, 0.520 * H, 0.052 * H),
              (sg * 0.106 * H * ws, 0.196 * L, 0.400 * H, 0.040 * H),
              (sg * 0.104 * H * ws, 0.200 * L, 0.300 * H, 0.028 * H),
              (sg * 0.100 * H * ws, 0.208 * L, 0.078 * H, 0.019 * H)], 0.055 * H)
        # 后肢：髋—膝—胫—飞节—球节（膝前、飞节后，形成羊后肢的 Z 形折角）
        limb([(sg * 0.115 * H * ws, -0.235 * L, 0.640 * H, 0.082 * H),
              (sg * 0.124 * H * ws, -0.155 * L, 0.480 * H, 0.060 * H),
              (sg * 0.122 * H * ws, -0.200 * L, 0.390 * H, 0.044 * H),
              (sg * 0.119 * H * ws, -0.262 * L, 0.300 * H, 0.031 * H),
              (sg * 0.113 * H * ws, -0.245 * L, 0.078 * H, 0.019 * H)], 0.060 * H)
        # 股部肌肉块（大腿），自腰腹向下收，形成明显的股部膨隆
        ell((sg * 0.120 * H * ws, -0.215 * L, 0.530 * H),
            (0.066 * H, 0.062 * L, 0.100 * H), 0.060 * H)
        # 前臂伸肌群（腕前膨隆，消除锥形）
        ell((sg * 0.112 * H * ws, 0.218 * L, 0.440 * H),
            (0.040 * H, 0.046 * L, 0.105 * H), 0.024 * H)
        # 前臂屈肌群（腕后膨隆）
        ell((sg * 0.100 * H * ws, 0.182 * L, 0.455 * H),
            (0.036 * H, 0.040 * L, 0.095 * H), 0.024 * H)
        # 小腿腓肠肌（跗关节上方膨隆）
        ell((sg * 0.125 * H * ws, -0.185 * L, 0.430 * H),
            (0.045 * H, 0.058 * L, 0.115 * H), 0.028 * H)
        # 关节点：肘 / 腕 / 膝 / 跗（明显的骨性膨隆）
        ell((sg * 0.110 * H * ws, 0.190 * L, 0.520 * H),
            (0.050 * H, 0.040 * L, 0.040 * H), 0.020 * H)   # 肘
        ell((sg * 0.104 * H * ws, 0.200 * L, 0.300 * H),
            (0.031 * H, 0.030 * L, 0.028 * H), 0.012 * H)   # 腕
        ell((sg * 0.124 * H * ws, -0.155 * L, 0.480 * H),
            (0.058 * H, 0.055 * L, 0.050 * H), 0.025 * H)   # 膝
        ell((sg * 0.119 * H * ws, -0.262 * L, 0.300 * H),
            (0.033 * H, 0.032 * L, 0.030 * H), 0.012 * H)   # 跗
        # 髋结节与坐骨结节（臀腰部骨点，破除浑圆感）
        ell((sg * 0.130 * H * ws, -0.245 * L, 0.880 * H),
            (0.040 * H, 0.040 * L, 0.030 * H), 0.022 * H)   # 髋结节
        ell((sg * 0.095 * H * ws, -0.315 * L, 0.800 * H),
            (0.035 * H, 0.032 * L, 0.030 * H), 0.022 * H)   # 坐骨结节

    # ---- 尾（白藏羊为短尾，贴臀后自然下垂）----
    cone((0.0, -0.348 * L, 0.800 * H), (0.0, -0.358 * L, 0.740 * H),
         0.017 * H, 0.012 * H, 0.010 * H)
    ell((0.0, -0.359 * L, 0.730 * H),
        (0.012 * H, 0.011 * L, 0.016 * H), 0.006 * H)
    return prims, horn_axis


def _sdf_eval(X, Y, Z, prims, body):
    """在网格点上求并集 SDF（平滑最小值，负值在体内）。

    body = (rx, rz, zc, ex)：躯干截面参数场（与 X 同形状），由站线插值得到。
    """
    d = np.full(X.shape, 1e3, np.float32)
    for kind, prm, k in prims:
        if kind == 'ell':
            c, r = prm
            qx = (X - c[0]) / r[0]
            qy = (Y - c[1]) / r[1]
            qz = (Z - c[2]) / r[2]
            k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
            k1 = np.sqrt((qx / r[0]) ** 2 + (qy / r[1]) ** 2 + (qz / r[2]) ** 2)
            di = k0 * (k0 - 1.0) / (k1 + 1e-6)
        elif kind == 'body':
            # 超椭圆截面放样：背线/腹线/半宽沿体轴连续变化，体侧略平
            rx, rz, zc, ex = body
            q = (np.abs(X) / rx) ** ex + (np.abs(Z - zc) / rz) ** ex
            di = (np.power(q, 1.0 / ex) - 1.0) * np.minimum(rx, rz)
        else:
            a, b, ra, rb = prm
            bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            l2 = bx * bx + by * by + bz * bz + 1e-12
            px, py, pz = X - a[0], Y - a[1], Z - a[2]
            t = np.clip((px * bx + py * by + pz * bz) / l2, 0, 1)
            dx = px - bx * t
            dy = py - by * t
            dz = pz - bz * t
            di = np.sqrt(dx * dx + dy * dy + dz * dz) - (ra + (rb - ra) * t)
        h = np.clip(0.5 + 0.5 * (di - d) / k, 0, 1)
        d = di * (1 - h) + d * h - k * h * (1 - h)
    return d


# ---- 羊只模板网格（规范体尺，进程内缓存，仅构建一次）----
# 真实 3D 模板（扫描/重建网格）可替换 _template_mesh 的返回值接入；
# 当前由解剖参数化 SDF 构建，含躯干/颈/头/卷角/四肢/蹄与骨骼标志起伏。
_CANON = (1.25, 0.92, 0.40 * 0.92)                       # (L0, H0, W0)
_TEMPLATE = {}


def _template_mesh():
    """规范体尺下的白藏羊无皮毛解剖模板网格（缓存，仅构建一次）。

    返回 (V0, F, N0, horn_axis0)：V0 顶点、F 面片、N0 顶点法向、horn_axis 角轴。
    """
    if 'sheep' not in _TEMPLATE:
        L0, H0, W0 = _CANON
        prims, horn_axis0 = _anatomy_prims(L0, H0, W0)
        V0, F, N0 = _surface_mesh(L0, H0, W0, prims)
        _TEMPLATE['sheep'] = (V0, F, N0, horn_axis0)
    return _TEMPLATE['sheep']


def _surface_mesh(L, H, W, prims):
    """由解剖参数集构造 SDF 并提取三角表面（含脊柱棘突脊与体侧肋弧）。

    返回 (V(N,3) 世界坐标, F(M,3) 面片索引, N(N,3) 顶点法向)。
    """
    from skimage import measure

    # 建模包围盒（含角部外扩与地面以下少许）
    xh = max(0.30 * H, 0.62 * W)
    lo = np.array([-xh, -0.42 * L, -0.01 * H], np.float32)
    hi = np.array([xh, 0.58 * L, 1.02 * H], np.float32)
    step = 0.0056 * H
    nx = int(np.ceil((hi[0] - lo[0]) / step)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / step)) + 1
    nz = int(np.ceil((hi[2] - lo[2]) / step)) + 1
    xs = lo[0] + np.arange(nx, dtype=np.float32) * step
    ys = lo[1] + np.arange(ny, dtype=np.float32) * step
    zs = lo[2] + np.arange(nz, dtype=np.float32) * step
    Yg, Xg = np.meshgrid(ys, xs, indexing='ij')          # (ny, nx)

    # 躯干截面参数场：站线沿体轴保形插值 → 背线/腹线/半宽/截面指数
    # 站线范围之外不生成躯干（否则两端截面会沿 y 无限延伸成方柱）
    sy, itp = _body_profile(L, H)
    yc = np.clip(ys, sy[0], sy[-1])
    iny = (ys >= sy[0]) & (ys <= sy[-1])
    zt = itp[0](yc) * H
    zb = itp[1](yc) * H
    rxp = np.where(iny, np.maximum(itp[2](yc) * H * (W / (0.40 * H)), 1e-3), 1e-3)
    ex = np.where(iny, np.maximum(itp[3](yc), 1.0), 1.0)
    zcp = np.where(iny, 0.5 * (zt + zb), 2.0 * H)
    rzp = np.where(iny, np.maximum(0.5 * (zt - zb), 1e-3), 1e-3)
    rx = np.repeat(rxp[:, None], nx, 1).astype(np.float32)
    rz = np.repeat(rzp[:, None], nx, 1).astype(np.float32)
    zc2 = np.repeat(zcp[:, None], nx, 1).astype(np.float32)
    exx = np.repeat(ex[:, None], nx, 1).astype(np.float32)
    body = (rx, rz, zc2, exx)

    # 逐 z 切片求 SDF（限内存）
    vol = np.empty((nz, ny, nx), np.float32)
    for i, zv in enumerate(zs):
        vol[i] = _sdf_eval(Xg, Yg, np.float32(zv), prims, body)

    # 骨骼起伏：脊柱棘突脊 + 肋弧（只在躯干体表附近生效，避免污染四肢）
    Zg = zs[:, None, None]
    Y3 = Yg[None, :, :]
    X3 = Xg[None, :, :]
    zb3 = (zc2 + rz)[None]
    q = (np.abs(X3) / rx[None]) ** exx[None] \
        + (np.abs(Zg - zc2[None]) / rz[None]) ** exx[None]
    dbody = (np.power(q, 1.0 / exx[None]) - 1.0) * np.minimum(rx, rz)[None]
    near = np.exp(-(dbody / (0.045 * H)) ** 2).astype(np.float32)
    spine = np.exp(-((Zg - zb3) / (0.022 * H)) ** 2) \
        * np.exp(-(X3 / (0.060 * H)) ** 2)                        # 背中线棘突脊
    rib = np.sin(2 * np.pi * Y3 / (0.070 * L)) \
        * np.exp(-((Zg - 0.640 * H) / (0.100 * H)) ** 2) \
        * np.exp(-((Y3 - 0.030 * L) / (0.230 * L)) ** 2) \
        * np.clip(np.abs(X3) / (0.130 * H), 0, 1)                  # 体侧肋弧
    vol -= (0.0050 * H * spine + 0.0016 * H * rib) * near

    solid = vol < 0
    if solid.sum() < 5000:
        raise ValueError("解剖建模失败：体表体素过少")

    verts, faces, normals, _ = measure.marching_cubes(
        vol, 0.0, spacing=(step, step, step), gradient_direction='descent')
    if len(faces) < 2000:
        raise ValueError("解剖建模失败：曲面过小")

    # 索引坐标 (z,y,x) → 世界坐标 (x,y,z)
    V = np.stack([lo[0] + verts[:, 2], lo[1] + verts[:, 1], lo[2] + verts[:, 0]], 1)
    N = np.stack([normals[:, 2], normals[:, 1], normals[:, 0]], 1)
    cen = V.mean(0)
    if float(((N * (V - cen)).sum(1)).mean()) < 0:
        N = -N
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    return V, faces, N


def _anatomical_cloud(L, H, W, target=200000, seed=42):
    """模板网格配准变形 → 表面采样 → 无毛肤色分区。

    1) 取规范体尺模板网格（仅构建一次）；2) 各向异性缩放注册到实测 (L,H,W)
       —— 各向异性缩放下顶点按 V'=V·s 变换、法向按 n'=n/s 后归一化；
    3) 面积加权均匀采样；4) 按位置分区着色（皮肤/腹侧/头/角/蹄）。

    返回 (P(N,3), Nrm(N,3), C(N,3) RGB∈[0,1])
    """
    rng = np.random.default_rng(seed)
    V0, F, N0, horn_axis0 = _template_mesh()
    L0, H0, W0 = _CANON
    s = np.array([W / W0, L / L0, H / H0], np.float32)   # (sx, sy, sz)
    V = V0 * s[None, :]
    N = N0 / s[None, :]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    rs = float((s[0] + s[1] + s[2]) / 3.0)
    horn_axis = [(nd * s[None, :], rd * rs) for nd, rd in horn_axis0]

    fw = _region_weights(V, F, H, L, horn_axis)
    P, Np = _sample_mesh(V, F, N, target, rng, face_w=fw)
    C = _color_cloud(P, H, L, horn_axis, rng)
    return P, Np, C


def _region_weights(V, F, H, L, horn_axis):
    """面片采样加密权重：角/耳/四肢/蹄/尾等细小结构表面积小，
    纯面积加权采样会过于稀疏而模糊，按区域加权使其点云致密清晰。"""
    FC = V[F].mean(1)
    w = np.ones(len(F), np.float64)
    w[FC[:, 2] < 0.47 * H] *= 4.0                     # 四肢
    w[FC[:, 2] < 0.055 * H] *= 2.0                    # 蹄
    ear = (FC[:, 1] > 0.330 * L) & (FC[:, 2] > 0.800 * H) \
        & (FC[:, 2] < 0.930 * H) & (np.abs(FC[:, 0]) > 0.075 * H)
    w[ear] *= 4.0                                     # 耳
    w[FC[:, 1] < -0.335 * L] *= 4.0                   # 尾
    dh = np.full(len(FC), 1e3)
    for nodes, rad in horn_axis:
        dd = np.linalg.norm(FC[:, None, :] - nodes[None, :, :], axis=2) - rad[None, :]
        dh = np.minimum(dh, dd.min(1))
    w[dh < 0.020 * H] *= 10.0                         # 角
    return w


def _sample_mesh(V, F, N, target, rng, face_w=None):
    """三角表面面积加权均匀采样 + 重心插值法向，返回 (P, Np)。

    face_w：可选的面片加密权重（细小结构加权，见 _region_weights）。
    """
    tri = V[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    if face_w is not None:
        area = area * face_w
    pr = area / (area.sum() + 1e-12)
    pick = rng.choice(len(F), size=int(target), p=pr)
    u = rng.random(len(pick))
    v = rng.random(len(pick))
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v
    P = (tri[pick, 0] * w[:, None] + tri[pick, 1] * u[:, None]
         + tri[pick, 2] * v[:, None])
    Np = (N[F[pick, 0]] * w[:, None] + N[F[pick, 1]] * u[:, None]
          + N[F[pick, 2]] * v[:, None])
    Np /= np.linalg.norm(Np, axis=1, keepdims=True) + 1e-9
    return P.astype(np.float32), Np.astype(np.float32)


def _color_cloud(P, H, L, horn_axis, rng):
    """按位置分区着色：皮肤（近端浅/远端深）/头部偏灰/吻部/象牙角/深灰蹄。"""
    SKIN = np.array([0.88, 0.745, 0.665], np.float32)
    SKIN_L = np.array([0.75, 0.585, 0.505], np.float32)
    MUZZLE = np.array([0.70, 0.555, 0.505], np.float32)
    HEAD = np.array([0.80, 0.660, 0.605], np.float32)
    HORN = np.array([0.90, 0.855, 0.735], np.float32)
    HOOF = np.array([0.24, 0.20, 0.18], np.float32)

    x3, y3, z3 = P[:, 0], P[:, 1], P[:, 2]
    t = np.clip((0.62 * H - z3) / (0.62 * H), 0, 1) ** 1.2
    C = SKIN[None, :] * (1 - t)[:, None] + SKIN_L[None, :] * t[:, None]

    # 头部皮肤略偏灰（无毛后额面/颊部色素较深），平滑过渡避免硬边
    hd = (np.clip((y3 - 0.340 * L) / (0.070 * L), 0, 1)
          * np.clip((z3 - 0.740 * H) / (0.080 * H), 0, 1))[:, None] * 0.45
    C = C * (1 - hd) + HEAD[None, :] * hd

    mz = np.clip((y3 - 0.470 * L) / (0.06 * L), 0, 1)[:, None]
    C = C * (1 - mz) + MUZZLE[None, :] * mz

    dh = np.full(len(P), 1e3, np.float32)
    for nodes, rad in horn_axis:
        dd = np.linalg.norm(P[:, None, :] - nodes[None, :, :], axis=2) - rad[None, :]
        dh = np.minimum(dh, dd.min(1))
    is_horn = dh < 0.014 * H
    C[is_horn] = HORN[None, :]

    is_hoof = z3 < 0.045 * H
    C[is_hoof] = HOOF[None, :]

    C *= (1.0 + rng.normal(0, 0.018, (len(C), 1))).astype(np.float32)
    return np.clip(C, 0, 1).astype(np.float32)


# =========================================================
# 2.5) 有皮毛（毛被）点云 —— 模拟 RGB-D 相机实拍到的毛被表面
# =========================================================
def _fleece_cloud(L, H, W, target=200000, seed=42):
    """有皮毛点云：模板表面沿法向外移毛被厚度 + 毛丛噪声。

    躯干被毛厚（约 3cm）、头面/四肢短毛、角蹄无毛——真实还原现场采集
    时"毛被使体廓虚胖"的效果，用于科普讲解毛被对体尺测量的影响。
    """
    rng = np.random.default_rng(seed)
    V0, F, N0, horn_axis0 = _template_mesh()
    L0, H0, W0 = _CANON
    s = np.array([W / W0, L / L0, H / H0], np.float32)
    V = V0 * s[None, :]
    N = N0 / s[None, :]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    rs = float((s[0] + s[1] + s[2]) / 3.0)
    horn_axis = [(nd * s[None, :], rd * rs) for nd, rd in horn_axis0]

    # 毛被厚度：躯干厚毛，头面短毛，四肢/胸下近无毛
    yn = V0[:, 1] / L0
    zn = V0[:, 2] / H0
    th = np.full(len(V0), 0.030 * H0, np.float32)
    th[yn > 0.30] = 0.005 * H0                       # 头面短毛
    th[zn < 0.55] = 0.004 * H0                       # 四肢/胸下近无毛
    for nodes, rad in horn_axis0:                    # 角部不外扩
        d = np.linalg.norm(V0[:, None, :] - nodes[None, :, :], axis=2) - rad[None, :]
        near = d.min(1) < 0.020 * H0
        th[near] = np.minimum(th[near], 0.002 * H0)
    clump = rng.normal(0.0, 0.30, len(V0)).astype(np.float32)   # 毛丛起伏
    Vf = V + N * ((th * (1.0 + clump)) * rs)[:, None]

    fw = _region_weights(Vf, F, H, L, horn_axis)
    P, Np = _sample_mesh(Vf, F, N, target, rng, face_w=fw)
    P += Np * rng.normal(0, 0.004 * H, (len(P), 1)).astype(np.float32)  # 毛尖抖动
    C = _fleece_color(P, H, L, horn_axis, rng)
    return P, Np, C


def _fleece_color(P, H, L, horn_axis, rng):
    """毛被着色：羊毛乳白为主，腹底/腿内侧略深，头面短毛略灰白，角/蹄保留本色。"""
    WOOL = np.array([0.930, 0.905, 0.845], np.float32)    # 毛被乳白
    WOOL_D = np.array([0.845, 0.815, 0.740], np.float32)  # 腹底背光毛
    FACE = np.array([0.900, 0.870, 0.800], np.float32)    # 头面短毛
    HORN = np.array([0.90, 0.855, 0.735], np.float32)
    HOOF = np.array([0.24, 0.20, 0.18], np.float32)

    y3, z3 = P[:, 1], P[:, 2]
    t = np.clip((0.72 * H - z3) / (0.72 * H), 0, 1) ** 1.3
    C = WOOL[None, :] * (1 - t)[:, None] + WOOL_D[None, :] * t[:, None]

    hf = np.clip((y3 - 0.33 * L) / (0.07 * L), 0, 1)[:, None] * 0.55
    C = C * (1 - hf) + FACE[None, :] * hf

    dh = np.full(len(P), 1e3, np.float32)
    for nodes, rad in horn_axis:
        dd = np.linalg.norm(P[:, None, :] - nodes[None, :, :], axis=2) - rad[None, :]
        dh = np.minimum(dh, dd.min(1))
    C[dh < 0.012 * H] = HORN[None, :]
    C[z3 < 0.05 * H] = HOOF[None, :]

    C *= (1.0 + rng.normal(0, 0.025, (len(C), 1))).astype(np.float32)
    return np.clip(C, 0, 1).astype(np.float32)


# =========================================================
# 2.6) 屠宰分割点云 —— 无皮毛解剖模型 + 白藏羊胴体八分割着色
#      依据《羊肉分割技术规范》(NY/T 1564) 与青海藏羊胴体特点
# =========================================================
_CARCASS_CUTS = [
    dict(id=1, name="颈部 · 颈肉", color="#E0A93E",
         pos="鬐甲前方至头后，颈部一周",
         use="活动量大、肌肉紧实有嚼劲；宜炖、酱、制馅"),
    dict(id=2, name="肩部 · 上脑", color="#4C9F70",
         pos="肩背脊两侧（第1~5胸椎）",
         use="脂肪沉积均匀、细嫩多汁，呈大理石纹；宜涮、烤、煎"),
    dict(id=3, name="肋部 · 肋排", color="#D0524C",
         pos="胸廓中段（第5~13肋骨）",
         use="肥瘦分层、肉厚骨细；手抓羊肉、烤羊排首选部位"),
    dict(id=4, name="腰部 · 外脊/里脊", color="#7A5C9E",
         pos="腰椎背侧（背最长肌）",
         use="胴体最嫩部位、瘦肉率高；高档涮肉、煎烤、西式羊排"),
    dict(id=5, name="臀部 · 臀腿肉", color="#3E7CB1",
         pos="后躯臀部至大腿（尾龙扒/针扒/烩扒/霖肉）",
         use="肌肉块大、瘦肉多、筋膜少；宜炒、烤、酱、风干肉"),
    dict(id=6, name="胸腹部 · 胸脯/腹腩", color="#C77B4A",
         pos="胸前与下腹壁（软肋以下）",
         use="肥瘦相间、筋膜较多；宜炖、卤、羊腩煲"),
    dict(id=7, name="前腿部 · 前腱子", color="#5FA8A0",
         pos="前肢腕关节以下（含前臂）",
         use="筋腱丰富、胶原蛋白多；酱、卤、慢炖后软糯"),
    dict(id=8, name="后腿部 · 后腱子", color="#8E6E3E",
         pos="后肢跗关节以下（含小腿）",
         use="筋多花少、风味浓；酱羊腱、卤味、煲汤"),
]


def _carcass_labels(P, L, H):
    """按胴体分割标准为每个点分配部位标签（0=头/尾/蹄非分割区，1~8=分割部位）。

    分割界线：四肢以腹线（z≈0.46H）为界，躯干以 y/L 体轴站线为界，
    上段（背侧）为 颈/肩/肋/腰/臀 五段，下段（胸腹壁）为胸脯/腹腩。
    """
    yn = P[:, 1] / L
    zn = P[:, 2] / H
    lab = np.zeros(len(P), np.int32)
    leg = zn < 0.46                                 # 腹线以下 → 四肢/胸下
    lab[leg & (yn > 0.05)] = 7                      # 前腿部
    lab[leg & (yn < -0.10)] = 8                     # 后腿部
    lab[leg & (yn >= -0.10) & (yn <= 0.05)] = 6     # 胸下
    trunk = ~leg
    up = zn >= 0.62                                 # 躯干背侧/腹侧分界
    lab[trunk & (yn >= 0.24) & (yn < 0.355)] = 1    # 颈部
    lab[trunk & (yn >= 0.08) & (yn < 0.24) & up] = 2     # 肩部·上脑
    lab[trunk & (yn >= 0.08) & (yn < 0.24) & ~up] = 6    # 前胸
    lab[trunk & (yn >= -0.06) & (yn < 0.08) & up] = 3    # 肋部
    lab[trunk & (yn >= -0.06) & (yn < 0.08) & ~up] = 6   # 腹腩
    lab[trunk & (yn >= -0.22) & (yn < -0.06) & up] = 4   # 腰部
    lab[trunk & (yn >= -0.22) & (yn < -0.06) & ~up] = 6  # 腹腩
    lab[trunk & (yn >= -0.36) & (yn < -0.22)] = 5        # 臀部
    return lab


def carcass_cuts_cloud(target=120000, seed=7):
    """白藏羊屠宰分割点云：规范体尺无皮毛解剖模型 + 胴体八分割部位着色。

    返回 (cloud6, labels, normals)：labels 0=头/尾/蹄（非分割区），1~8 对应
    _CARCASS_CUTS 中的分割部位。
    """
    L, H, W = _CANON
    P, Np, _ = _anatomical_cloud(L, H, W, target=target, seed=seed)
    lab = _carcass_labels(P, L, H)
    cmap = {0: (170, 176, 180)}
    for c in _CARCASS_CUTS:
        h = c["color"].lstrip("#")
        cmap[c["id"]] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    rgb = np.array([cmap[int(v)] for v in lab], np.float32)
    cloud = np.concatenate([P, rgb], 1).astype(np.float32)
    return cloud, lab, Np


def _measure_side(img):
    """侧视图测量：体高/体长比、包围盒、掩码"""
    mask = segment_sheep(img)
    ys, xs = np.where(mask > 0)
    if len(xs) < 200:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return {"bbox": (x0, x1, y0, y1),
            "ratio": (y1 - y0) / max(x1 - x0, 1),
            "mask": mask}


# =========================================================
# 3) 多视角布局与融合
# =========================================================
def view_layout(view_mode):
    """各视角模式 → [(kind, 方位角θ°), ...]

    side：水平环绕相机（θ 为绕世界 Z 轴方位角，0°=正前方）
    top ：顶视相机（俯视，图像上方对应世界 -Y）
    命名与 config.VIEW_MODES 对齐：2=[前侧,正侧] 3=[左,顶,右] 8=8方位
    """
    if view_mode == 2:
        return [("side", 90.0), ("side", 0.0)]   # 与前端格子标签一致：视角1·正侧、视角2·前侧
    if view_mode == 8:
        return [("side", i * 45.0) for i in range(8)]
    return [("side", 90.0), ("top", 0.0), ("side", 270.0)]      # 3视角：左/顶/右



PART_COLORS_RGB = {
    "horn": (222, 146, 32),      # 羊角：琥珀金
    "head": (52, 122, 226),      # 头部：蓝
    "neck": (60, 200, 200),      # 羊颈：青（头与躯干之间的窄桥）
    "torso": (26, 166, 120),     # 躯干：绿
    "limbs": (140, 100, 216),    # 四肢：紫
    "hoof": (216, 70, 62),       # 羊蹄：红
}
PART_LABELS = {"horn": "羊角", "head": "头部", "neck": "羊颈",
               "torso": "躯干", "limbs": "四肢", "hoof": "羊蹄"}


def _bbox_of(mask):
    ys, xs = np.nonzero(mask > 0)
    if xs.size < 200:
        return None
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def _top_axis(mask):
    """顶视剪影主轴（对齐世界X）与长短轴像素长度"""
    ys, xs = np.nonzero(mask > 0)
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], 1).astype(np.float32)
    w, v = np.linalg.eigh(pts.T @ pts / max(len(pts), 1))
    major = v[:, int(np.argmax(w))]
    phi = float(np.arctan2(major[1], major[0]))
    t = pts @ major
    n = pts @ np.array([-major[1], major[0]], np.float32)
    return (phi, float(t.max() - t.min()), float(n.max() - n.min()),
            (float(xs.mean()), float(ys.mean())))


_DEPTH_NET = None
_DEPTH_DIR = Path(__file__).resolve().parent.parent / "models" / "depth_v2_small"


def _depth_model():
    """深度模型懒加载（Depth Anything V2 Small，本地权重，进程内缓存）"""
    global _DEPTH_NET
    if _DEPTH_NET is False:
        return None
    if _DEPTH_NET is None:
        try:
            import torch
            from transformers import (AutoImageProcessor,
                                      AutoModelForDepthEstimation)
            proc = AutoImageProcessor.from_pretrained(
                str(_DEPTH_DIR), local_files_only=True)
            net = AutoModelForDepthEstimation.from_pretrained(
                str(_DEPTH_DIR), local_files_only=True).eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net.to(dev)
            _DEPTH_NET = (proc, net, dev)
        except Exception:
            _DEPTH_NET = False
            return None
    return _DEPTH_NET


def _predict_depth(img_bgr):
    """单张照片的相对深度图（与图像同尺寸；数值越大越远）"""
    m = _depth_model()
    if m is None:
        return None
    import torch
    from PIL import Image
    proc, net, dev = m
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inp = proc(images=Image.fromarray(rgb), return_tensors="pt")
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.no_grad():
        out = net(**inp)
    d = torch.nn.functional.interpolate(
        out.predicted_depth.unsqueeze(1), size=rgb.shape[:2],
        mode="bicubic", align_corners=False)[0, 0]
    return d.detach().cpu().numpy()


def _clean_cloud(P, C, res):
    """连通域清理 + 统计离群点剔除，去除悬浮碎片"""
    from scipy import ndimage
    mn = P.min(0)
    key = np.floor((P - mn) / res).astype(np.int64)
    shape = tuple(key.max(0) + 1)
    grid = np.zeros(shape, bool)
    grid[key[:, 0], key[:, 1], key[:, 2]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        # 细腿、羊角尖、耳等结构体积小，在照片里与主体断开时会成为独立连通域；
        # 阈值过低会删掉真实四肢，过高又会残留悬浮碎点。取 0.1% 且不低于 40
        # 个体素——比旧 0.2% 更宽松，保证四肢与羊角不被误删。
        keep_lab = np.where(sizes >= max(sizes.max() * 0.001, 40))[0]
        keep_lab = keep_lab[keep_lab > 0]
        keep = np.isin(lab[key[:, 0], key[:, 1], key[:, 2]], keep_lab)
        P, C = P[keep], C[keep]
    try:
        from scipy.spatial import cKDTree
        k = min(9, len(P))
        d, _ = cKDTree(P).query(P, k=k, workers=-1)
        md = d[:, 1:].mean(1)
        thr = md.mean() + 2.5 * md.std()          # 2.5σ：去除飘散噪点，细腿点仍保留
        keep = md <= thr
        P, C = P[keep], C[keep]
    except Exception:
        pass
    return P, C


def _estimate_normals(P, k=16):
    """kNN 局部 PCA 法向估计（无 scipy 时退化为径向法向）"""
    try:
        from scipy.spatial import cKDTree
    except Exception:
        c = np.median(P, 0)
        n = P - c
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-6)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)), workers=-1)
    nb = P[idx] - P[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vec = np.linalg.eigh(cov)
    nrm = vec[:, :, 0]
    nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6)
    return nrm.astype(np.float32)


def _belly_from_mask(mask, s, vg, H):
    """从侧视剪影求腹部线高度（米）。

    自下而上逐行统计最长连续前景段占躯干行宽的比例：
    四肢区域有多段（腿与腿之间有缝隙），腹部以上躯干连成一段。
    比例首次超过 0.62 的行即为腹部线，直接来自照片轮廓，不做解剖假设。
    """
    ys, xs = np.nonzero(mask > 0)
    if xs.size < 200:
        return 0.45 * H
    # 参考宽度取"躯干行宽"的稳健上界，而不是包围盒宽度：包围盒宽度含羊角
    # 前后伸出的部分，用它做分母会让躯干行永远达不到比例阈值，腹部线被抬高。
    row_max = []
    for i in range(int(ys.min()), int(ys.max()) + 1):
        runs = _row_runs(mask, i)
        if runs:
            row_max.append(max(b - a + 1 for a, b in runs))
    bw = float(np.percentile(row_max, 90)) if row_max else float(xs.max() - xs.min() + 1)
    belly = 0.45 * H
    for i in range(int(ys.max()), int(ys.min()), -1):
        row = mask[i] > 0
        if not row.any():
            continue
        best = cur = 0
        for b in row:
            cur = cur + 1 if b else 0
            if cur > best:
                best = cur
        if best / max(bw, 1.0) > 0.62:
            belly = (vg - i) / max(s, 1e-6)
            break
    return float(np.clip(belly, 0.20 * H, 0.55 * H))


def _head_sign_from_mask(mask):
    """由侧视剪影判断头部朝哪一侧：头端轮廓面积小（吻部尖、颈下有缺口）。

    返回 +1 表示头在图像右端（world X 小的一端，见转台投影 u = cu - X*s），
    -1 表示头在左端。
    """
    ys, xs = np.nonzero(mask > 0)
    if xs.size < 200:
        return 1
    x0, x1 = xs.min(), xs.max()
    w = x1 - x0 + 1
    band = max(int(0.12 * w), 8)
    left = int((mask[:, x0:x0 + band] > 0).sum())
    right = int((mask[:, x1 - band + 1:x1 + 1] > 0).sum())
    return 1 if right < left else -1


def _head_frac_from_mask(mask, s, L, head_sign=1):
    """头端占比：自头部一端向内扫描剪影，单列高度超过 0.15·体长处即颈部起点。

    侧视剪影里头部（含羊角）是一段细窄的前伸结构，颈部/胸廓在它后面陡然
    变高。以此实测界线确定头部在体长方向的占比，避免把胸颈一大块都染成
    头部颜色。
    """
    ys, xs = np.nonzero(mask > 0)
    if xs.size < 200:
        return 0.32
    x0, x1 = int(xs.min()), int(xs.max())
    span = max(x1 - x0 + 1, 1)
    thr = 0.15 * L * s
    edge = x1 if head_sign > 0 else x0
    step = -1 if head_sign > 0 else 1
    cut, c = edge, edge
    while x0 <= c <= x1:
        col = np.nonzero(mask[:, c] > 0)[0]
        if col.size and (col.max() - col.min() + 1) >= thr:
            break
        cut = c
        c += step
    return float(np.clip(abs(edge - cut) / span, 0.14, 0.40))


def _assign_parts(P, H, belly, head_sign=1, head_frac=0.32):
    """按重建几何划分部位（无外部模板）。

    belly 为侧视照片剪影实测的腹部线高度（地面起算），之下为四肢；
    head_sign 给出来自侧视剪影的头端朝向（+1：头在 X 小的一端）；
    head_frac 为头部（含羊角）在体长方向的实测占比，头端该范围内的上部
    再按横向展开区分羊角（向两侧展开）与头部（居中）；
    头端之外紧邻的 10% 体长段为羊颈（头与躯干之间的窄桥）；
    最低 4.5% 高度为羊蹄。全部界线来自实测剪影，不用解剖模板。
    """
    x, z = P[:, 0], P[:, 2]
    span = float(x.max() - x.min()) or 1.0
    neck_span = 0.10 * span
    if head_sign > 0:
        head_edge = x.min()
        head_end = head_edge + head_frac * span
        neck_end = head_end + neck_span
        in_head = x < head_end
        in_neck = (x >= head_end) & (x < neck_end)
    else:
        head_edge = x.max()
        head_end = head_edge - head_frac * span
        neck_end = head_end - neck_span
        in_head = x > head_end
        in_neck = (x <= head_end) & (x > neck_end)

    labels = np.full(len(P), "torso", dtype=object)
    labels[z < belly] = "limbs"
    labels[z < 0.045 * H] = "hoof"
    labels[in_head & (z >= belly)] = "head"
    labels[in_neck & (z >= belly)] = "neck"
    # 羊角与头同处头端上部（抬头姿态下高度界限无法分开二者），改按横向位置
    # 区分：羊角向两侧展开，面部居中。阈值取该区域横向展开范围的 35%——
    # 正面照里羊角横向伸出到体宽以外，面部只占中间很窄一条。
    top = in_head & (z >= belly)
    if top.any():
        lat = np.abs(P[top, 1])
        thr = 0.35 * float(np.percentile(lat, 99))
        labels[top & (np.abs(P[:, 1]) > thr)] = "horn"
    return labels, belly


# =========================================================
# 3.5) 无皮毛表面：去皮下脂肪 + 肌纤维纹理
# =========================================================
def _furless_surface(P, N, H, L, belly, head_sign, head_frac, rng):
    """有毛表面 → 无皮毛表面：沿法向内移皮下脂肪厚度 + 肌纤维纹理扰动。

    皮下脂肪厚度按解剖部位变化（躯干厚、颈次之、头薄、四肢薄、蹄为零），
    内移后露出肌肉与脂肪界面；再沿体轴方向叠加高频肌纤维条带扰动，使
    兰伯特光照渲染时肌纤维纹理清晰可见——肩、背、臀、股等大肌群尤为明显。
    返回 (P2, N2)：去毛后的表面点与更新法向。
    """
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    span = float(x.max() - x.min()) or 1.0
    if head_sign > 0:
        head_edge = x.min()
        head_end = head_edge + head_frac * span
        neck_end = head_end + 0.10 * span
    else:
        head_edge = x.max()
        head_end = head_edge - head_frac * span
        neck_end = head_end - 0.10 * span

    # ---- 皮下脂肪厚度（米），按部位 ----
    fat = np.full(len(P), 0.032, np.float32)             # 躯干：约 3.2 cm
    fat[z < belly] = 0.012                               # 四肢：约 1.2 cm
    fat[z < 0.045 * H] = 0.0                             # 蹄：无
    if head_sign > 0:
        head_mask = x < head_end
        neck_mask = (x >= head_end) & (x < neck_end)
    else:
        head_mask = x > head_end
        neck_mask = (x <= head_end) & (x > neck_end)
    fat[head_mask & (z >= belly)] = 0.006                # 头：约 0.6 cm
    fat[neck_mask & (z >= belly)] = 0.020                # 颈：约 2.0 cm
    # 腹部脂肪略厚（腹腩）
    fat[(z < belly + 0.04 * H) & (z >= belly) & (~neck_mask) & (~head_mask)] = 0.040

    # 沿法向内移（皮下脂肪界面）
    P2 = P - N * fat[:, None]

    # ---- 肌纤维纹理：沿体轴(X)方向的高频正弦条带，振幅 ~3-5 mm ----
    # 肌纤维沿身体长轴走行，条纹间距约 2.5 cm；叠加低频包络模拟肌束分组。
    fx = 2.0 * np.pi / 0.025                              # 体轴方向空间频率
    fz = 2.0 * np.pi / 0.040                              # 高度方向略疏
    fiber = (0.0045 * np.sin(fx * x + 0.6 * np.sin(fz * z))
             + 0.0018 * np.sin(2.1 * fx * x + 0.3 * z))
    # 肌群调制：大肌群（肩/背/臀/股）肌纤维明显，头部与蹄部无
    muscle_w = np.ones(len(P), np.float32)
    muscle_w[z < belly] *= 0.35                           # 四肢肌纤维较弱
    muscle_w[head_mask] *= 0.0
    muscle_w[z < 0.045 * H] = 0.0
    # 肩部、臀部肌群增强
    if head_sign > 0:
        shoulder = (x > neck_end) & (x < neck_end + 0.18 * span) & (z >= belly)
        rump = (x < head_edge + 0.30 * span) & (x > head_edge + 0.10 * span) & (z >= belly)
    else:
        shoulder = (x < neck_end) & (x > neck_end - 0.18 * span) & (z >= belly)
        rump = (x > head_edge - 0.30 * span) & (x < head_edge - 0.10 * span) & (z >= belly)
    muscle_w[shoulder] *= 1.6
    muscle_w[rump] *= 1.5

    # 扰动沿法向方向，使光照能"看见"肌纤维起伏
    P2 = P2 + N * (fiber * muscle_w)[:, None]

    # ---- 法向更新：由位移场近似求新表面法向 ----
    # 位移 d = N * (fiber * muscle_w - fat)，其梯度近似给出法向修正。
    # 简化：在小邻域内用局部 PCA 重估法向代价过高，这里对法向做一阶修正：
    # 沿体轴方向位移的导数主要改变法向的横向分量。
    dfiber_dx = fx * 0.0045 * np.cos(fx * x + 0.6 * np.sin(fz * z)) * muscle_w
    # 法向修正：n' ≈ n - ∇(位移沿法向分量)，保留近似
    dN = np.zeros_like(N)
    dN[:, 0] = -dfiber_dx                     # 沿 X 的位移梯度修正法向 X 分量
    N2 = N + dN
    N2 /= (np.linalg.norm(N2, axis=1, keepdims=True) + 1e-9)
    return P2.astype(np.float32), N2.astype(np.float32)


def _muscle_color(P, H, L, belly, head_sign, head_frac, rng):
    """无皮毛着色：肤色基底 + 肌纤维红棕条纹 + 肌群明暗分区。

    肌纤维沿体轴走行，用沿 X 方向的高频亮度条纹模拟肌纤维束；
    大肌群（肩/背/臀/股）略深、肌间隔略浅，使肌肉纹理在渲染中清晰可辨。
    """
    SKIN = np.array([0.88, 0.74, 0.66], np.float32)       # 浅肤色
    MUSCLE = np.array([0.72, 0.42, 0.36], np.float32)     # 肌纤维红棕
    TENDON = np.array([0.82, 0.78, 0.70], np.float32)     # 肌腱/肌间隔浅
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    span = float(x.max() - x.min()) or 1.0
    if head_sign > 0:
        head_end = x.min() + head_frac * span
        neck_end = head_end + 0.10 * span
    else:
        head_end = x.max() - head_frac * span
        neck_end = head_end - 0.10 * span

    # 基础肤色，腹侧略深
    t = np.clip((0.62 * H - z) / (0.62 * H), 0, 1) ** 1.1
    C = SKIN[None, :] * (1 - t)[:, None] + MUSCLE[None, :] * (t * 0.35)[:, None]

    # 肌纤维条纹：沿体轴方向的明暗条带
    fx = 2.0 * np.pi / 0.025
    stripe = 0.5 + 0.5 * np.sin(fx * x + 0.5 * np.sin(2 * np.pi * z / 0.04))
    # 条纹只作用于肌肉区（躯干背侧、四肢上部），头部/蹄部不明显
    muscle_zone = (z >= belly) & (z < 0.92 * H)
    if head_sign > 0:
        muscle_zone &= (x >= neck_end) | (x <= head_end)  # 躯干（不含头颈）
    else:
        muscle_zone &= (x <= neck_end) | (x >= head_end)
    mix = (stripe * muscle_zone).astype(np.float32)
    C = C * (1 - mix[:, None] * 0.35) + MUSCLE[None, :] * (mix[:, None] * 0.35)

    # 肌间隔（亮线）：低频沿体轴的浅色带
    seam = 0.5 + 0.5 * np.sin(2 * np.pi * x / 0.09)
    seam_w = (seam > 0.82) & muscle_zone
    C[seam_w] = C[seam_w] * 0.5 + TENDON[None, :] * 0.5

    # 肌群明暗分区：肩部、臀部略深（肌肉厚实）
    if head_sign > 0:
        shoulder = (x > neck_end) & (x < neck_end + 0.18 * span) & (z >= 0.55 * H)
        rump = (x < x.min() + 0.30 * span) & (x > x.min() + 0.10 * span) & (z >= 0.55 * H)
    else:
        shoulder = (x < neck_end) & (x > neck_end - 0.18 * span) & (z >= 0.55 * H)
        rump = (x > x.max() - 0.30 * span) & (x < x.max() - 0.10 * span) & (z >= 0.55 * H)
    C[shoulder] *= 0.88
    C[rump] *= 0.90

    # 蹄部深色
    C[z < 0.045 * H] = np.array([0.24, 0.20, 0.18], np.float32)
    # 微噪声：皮肤毛孔质感
    C *= (1.0 + rng.normal(0, 0.020, (len(C), 1))).astype(np.float32)
    return np.clip(C, 0, 1).astype(np.float32)


def _fleece_fluff(P, N, H, L, belly, head_sign, head_frac, rng):
    """有皮毛表面：沿法向外移毛被厚度 + 毛丛噪声，模拟毛被虚胖与蓬松感。

    躯干被毛厚（约 3cm）、头面短毛、四肢/胸下近无毛——还原现场采集时
    毛被使体廓虚胖的效果。毛尖抖动增加蓬松感与毛丛颗粒质感。
    """
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    span = float(x.max() - x.min()) or 1.0
    if head_sign > 0:
        head_end = x.min() + head_frac * span
    else:
        head_end = x.max() - head_frac * span

    # 毛被厚度（米）
    th = np.full(len(P), 0.030, np.float32)               # 躯干：3 cm
    th[z < belly] = 0.004                                  # 四肢：短毛
    th[z < 0.045 * H] = 0.0                                # 蹄：无毛
    if head_sign > 0:
        th[x < head_end] = 0.006                           # 头面：短毛
    else:
        th[x > head_end] = 0.006
    # 毛丛起伏：每点随机 ±30%
    clump = rng.normal(0.0, 0.30, len(P)).astype(np.float32)
    P2 = P + N * (th * (1.0 + clump))[:, None]
    # 毛尖抖动：蓬松颗粒感
    P2 += N * rng.normal(0, 0.004 * H, (len(P), 1)).astype(np.float32)
    return P2.astype(np.float32)


def _row_runs(mask, row, min_len=4):
    """掩码某一行的前景像素区间（闭区间，按行内从左到右）

    一行里的多段分别对应照片中真实存在的分离结构——两前腿之间的空隙、
    羊角与头部之间的空隙，逐段保留才能重建出四肢与羊角。
    """
    r = (mask[row] > 0).astype(np.int8)
    d = np.diff(np.r_[0, r, 0])
    st = np.nonzero(d == 1)[0]
    en = np.nonzero(d == -1)[0]
    return [(int(a), int(b - 1)) for a, b in zip(st, en) if b - a >= min_len]


def _merge_runs(runs, max_gap=6):
    """把像素间隙很小的相邻区间合并（蹄部高光碎裂、毛尖分叉造成的小缺口）。"""
    if not runs:
        return runs
    out = [list(runs[0])]
    for a, b in runs[1:]:
        if a - out[-1][1] <= max_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


# 椭圆截面放样的超椭圆指数：2 为纯椭圆，数值越大截面越接近矩形（剪影
# 信息本身没有截面形状，取略大于 2 的圆角矩形使躯干不显单薄、四肢在与
# 躯干衔接处不至于收缩成尖）
SUPERE = 2.6


def _elliptical_field(X, Y, zs, side_v, front_v):
    """两正交视角（正侧 + 前侧）的椭圆截面放样隐式场（>0 为羊体内部）。

    对每个高度层 z：
      · 侧视照片该行前景的**每一段** → 一个沿世界 X 的椭圆（中心 cx、
        半轴 A）；躯干层只有一段，腿所在层有多段（前后腿分开），逐段
        各自成腿，不会把两条腿连成一整片横板；
      · 前视照片该行的各段前景 → 每段一个以段中心 cy_k、段半宽 B_k 为
        Y 半轴的椭圆（左右腿、左右羊角各自分开）；
      · 同层所有椭圆取并集。
    椭圆沿 X 恒为 A、沿 Y 恒为 B_k，因此重建体在侧视与前视方向上的投影
    轮廓与上传照片的剪影逐一吻合；截面本身连续圆滑，不会出现两视角可视
    外壳固有的长方体棱角。
    """
    nx, ny, nz = X.shape
    PHI = np.full((nx, ny, nz), -2.0, np.float32)
    hm, wm = side_v["mask"].shape[:2]
    hf, wf = front_v["mask"].shape[:2]

    def _last_row(mask):
        """自下而上最靠下、仍有成段前景的行（蹄底因阴影剔除略高于包围盒底边）。"""
        for r in range(mask.shape[0] - 1, -1, -1):
            if sum(b - a + 1 for a, b in _row_runs(mask, r)) >= 6:
                return r
        return mask.shape[0] - 1

    rs_bot = {"side": _last_row(side_v["mask"]), "front": _last_row(front_v["mask"])}
    for k, z in enumerate(zs):
        row = min(int(round(side_v["vg"] - z * side_v["s"])), rs_bot["side"])
        if row < 0 or row >= hm:
            continue
        runs = _merge_runs(_row_runs(side_v["mask"], row), 8)
        if not runs:
            continue
        frow = min(int(round(front_v["vg"] - z * front_v["s"])), rs_bot["front"])
        if frow < 0 or frow >= hf:
            continue
        bands = []
        for a, b in _merge_runs(_row_runs(front_v["mask"], frow), 8):
            cy = ((a + b) / 2.0 - front_v["cu"]) / front_v["s"]
            B = max((b - a + 1) / (2.0 * front_v["s"]), 2e-3)
            bands.append((cy, B))
        if not bands:
            continue
        best = np.full((nx, ny), -2.0, np.float32)
        for u0, u1 in runs:
            xa = (side_v["cu"] - u1) / side_v["s"]
            xb = (side_v["cu"] - u0) / side_v["s"]
            cx, A = (xa + xb) / 2.0, max((xb - xa) / 2.0, 2e-3)
            ax = np.abs((X[:, :, k] - cx) / A) ** SUPERE
            for cy, B in bands:
                by = np.abs((Y[:, :, k] - cy) / B) ** SUPERE
                r = (ax + by) ** (1.0 / SUPERE)
                best = np.maximum(best, 1.0 - r)
        PHI[:, :, k] = best
    return PHI


def _visual_hull_field(X, Y, Z, views, map_coordinates, smooth_k=0.015):
    """多视角剪影符号距离场取交集：平滑可视外壳。

    对每个体素中心，按各视角方位角投影到剪影的符号距离场（SDF），取所有
    视角 SDF 的交集即为羊体内部。这正是 Open3D carve_silhouette 的体素
    雕刻算法：体素落在任一视角剪影外即被"雕刻"移除，剩余体素构成多视角
    剪影交集的可视外壳。

    关键：用 SDF 平滑最小（smooth-min）替代硬 min。硬 min 对 2 视角会得到
    矩形截面（侧视 X 范围 × 前视 Y 范围），渲染出"面包箱"躯干；smooth-min
    `smin(a,b) = -k·ln(e^{-a/k} + e^{-b/k})` 在两 SDF 接近处把角向内圆角化，
    得到自然圆润的体廓，而在某一 SDF 远大于另一处退化为该 SDF 本身（不改变
    剪影约束的主体范围）。k 为圆角半径（米），默认 1.5cm，对躯干明显、对
    细腿/羊角几乎无影响。
    """
    nx, ny, nz = X.shape
    Xf, Yf, Zf = X.ravel(), Y.ravel(), Z.ravel()
    for v in views:
        m = (v["mask"] > 0).astype(np.uint8)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        v["sd"] = (din - dout).astype(np.float32)
    F = None
    for v in views:
        h, w = v["mask"].shape[:2]
        if v["kind"] == "side":
            th = np.deg2rad(v["theta"])
            xc = -Xf * np.sin(th) + Yf * np.cos(th)
            u = v["cu"] + xc * v["s"]
            vv = v["vg"] - Zf * v["s"]
        else:
            phi = v["phi"]
            u = v["cu"] + v["s"] * (Xf * np.cos(phi) - Yf * np.sin(phi))
            vv = v["cv"] + v["s"] * (Xf * np.sin(phi) + Yf * np.cos(phi))
        ok = (u >= 0) & (u < w - 1) & (vv >= 0) & (vv < h - 1)
        uc = np.clip(u, 0, w - 1)
        vc = np.clip(vv, 0, h - 1)
        sd = map_coordinates(v["sd"], [vc, uc], order=1, mode="nearest") / v["s"]
        sd = np.where(ok, sd, -1.0).astype(np.float32)
        if F is None:
            F = sd
        else:
            # 平滑最小：指数形式，避免数值溢出（clamp 指数）
            a = F / smooth_k
            b = sd / smooth_k
            m = np.maximum(a, b)
            F = (m - np.log(np.exp(a - m) + np.exp(b - m))) * smooth_k
    return F.reshape(nx, ny, nz)


def images_to_pointcloud(images, view_mode=3, body_len=1.25, body_h=0.85,
                         stride=1, max_dim=960, seed=42, coat="skin"):
    """多视角 RGB 照片 → 白藏羊三维点云（多视角剪影重建）。

    几何直接来自上传照片，不使用参数化模板，也不做解剖形状假设：
      1) 每张照片自动修正（去偏色/提亮/居中裁剪）后分割出羊只前景；
      2) 以剪影高度=体高定标像素尺度，体长/体宽由各视角剪影实测；
      3) 按转台方位角把剪影反投影为符号距离场，多视角取交集得到
         可视外壳（羊角、头部、躯干、四肢、蹄的轮廓全部来自照片剪影），
         再高斯平滑并以 Marching Cubes 提取亚体素精度连续曲面；
      4) 每点颜色取自照片同位置的真实像素（多视角平均）；
      5) 按重建几何划分羊角/头部/躯干/四肢/羊蹄并输出部位配色。

    未使用单目深度：相对深度的绝对尺度不可靠，作为硬约束雕刻会把
    实体削穿、产生条带状破面，因此几何只由照片剪影决定。

    coat="skin"   无皮毛结构：融合后横截面等比收缩约 2cm（去毛被厚度）
    coat="fleece" 有皮毛表面：保留照片实测轮廓

    返回 dict: cloud(N,6) / normals / texture_colors(N,3) / part_rgb /
              per_view / stats
    """
    layout = view_layout(view_mode)
    H = float(body_h)
    views, per_view = [], []
    for i, img in enumerate(images):
        if img is None:
            continue
        kind, theta = layout[min(i, len(layout) - 1)]
        # auto_correct 内部已完成分割（裁剪需要掩码），直接复用避免重复推理
        img, corrections, _nat, mask = auto_correct(img, kind)
        if max(img.shape[:2]) > max_dim:
            r = max_dim / max(img.shape[:2])
            img = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        bb = _bbox_of(mask)
        if bb is None:
            raise ValueError(f"视角{i + 1}未能分割出羊只轮廓，请换背景更干净的照片")
        views.append({"kind": kind, "theta": theta, "img": img, "mask": mask,
                      "bbox": bb})
        per_view.append({"name": f"视角{i + 1}", "kind": kind, "theta": theta,
                         "n_points": 0, "corrections": corrections,
                         "thumb": _thumb_b64(img)})
    if not views:
        raise ValueError("没有可用的输入图像")

    # ---- 两视角方位判定：按剪影宽高比区分"侧身"与"正面"，不依赖上传顺序 ----
    # 羊侧身站立时剪影宽：高 ≈ 1.25，正面朝向镜头时 ≈ 0.77（含羊角左右展开
    # 也仍明显小于侧身）。若按上传顺序硬指派，正面照会被当成侧视剪影，体长
    # 退化为羊角展开宽度（约 0.65 m），重建整体压扁——因此以实测宽高比为准。
    if view_mode == 2 and len(views) == 2:
        ar = [(v["bbox"][1] - v["bbox"][0] + 1) /
              float(max(v["bbox"][3] - v["bbox"][2] + 1, 1)) for v in views]
        if max(ar) > 1.2 * max(min(ar), 1e-3):
            side_i = int(np.argmax(ar))
            for i, v in enumerate(views):
                v["theta"] = 90.0 if i == side_i else 0.0
                per_view[i]["theta"] = v["theta"]

    # ---- 尺度定标：剪影高度=体高，体长/体宽由剪影实测 ----
    len_ests, wid_ests = [], []
    for v in views:
        x0, x1, y0, y1 = v["bbox"]
        v["s"] = (y1 - y0 + 1) / H
        v["cu"] = (x0 + x1) / 2.0
        v["vg"] = y1
        w_px = x1 - x0 + 1
        if v["kind"] == "side":
            th = np.deg2rad(v["theta"])
            if abs(np.sin(th)) > 0.7:
                len_ests.append(w_px / v["s"])
            elif abs(np.cos(th)) > 0.7:
                wid_ests.append(w_px / v["s"])
        else:
            phi, major_px, minor_px, (cx, cy) = _top_axis(v["mask"])
            v["phi"], v["cu"], v["cv"] = phi, cx, cy
            v["major_px"], v["minor_px"] = major_px, minor_px
    L = float(np.median(len_ests)) if len_ests else float(body_len)
    L = float(np.clip(L, 0.55 * H, 2.2 * H))
    w_m = []
    for v in views:
        if v["kind"] == "top":
            w_m.append(v["minor_px"] * (L / max(v["major_px"], 1.0)))
        elif abs(np.cos(np.deg2rad(v["theta"]))) > 0.7:
            w_m.append((v["bbox"][1] - v["bbox"][0] + 1) / v["s"])
    W = float(np.median(w_m)) if w_m else 0.42 * L
    W = float(np.clip(W, 0.20 * L, 0.62 * L))
    # 体宽报告值取前视剪影躯干段实测行宽（前视包围盒宽度含羊角左右展开，
    # 不代表体宽）：逐行取最长前景段宽，取 88 分位＝最宽的躯干层；
    # 重建网格仍按包围盒放宽，避免羊角被网格边界截断。
    w_body = []
    for v in views:
        if v["kind"] != "side" or abs(np.cos(np.deg2rad(v["theta"]))) <= 0.7:
            continue
        ws = []
        for r in range(v["mask"].shape[0]):
            runs = _row_runs(v["mask"], r)
            if runs:
                ws.append(max(b - a + 1 for a, b in runs) / v["s"])
        if ws:
            w_body.append(float(np.percentile(ws, 88)))
    W_body = float(np.median(w_body)) if w_body else W
    W_body = float(np.clip(W_body, 0.20 * L, 0.62 * L))
    for v in views:
        if v["kind"] == "top":
            # 与侧视一致使用像素/米，保证顶视剪影反投影到统一物理坐标。
            v["s"] = max(v["major_px"], 1.0) / L

    # ---- 体内隐式场：统一使用剪影可视外壳（Open3D carve_silhouette 模式）----
    # 体素投影到各视角剪影，取所有视角 SDF 的最小值（交集）即为羊体内部。
    # 2/3/8 视角统一处理：2 视角为侧视+前视剪影的交集，3/8 视角为多视角
    # 剪影交集——截面形状完全由上传照片剪影决定，不再做椭圆截面假设。
    # 分辨率提升至 L/340（约 3mm），以捕捉羊角、耳、腿与肌纤维细节。
    res = float(np.clip(max(L, H) / 340.0, 0.003, 0.008))
    nx = max(int(np.ceil(L / res)), 12)
    ny = max(int(np.ceil(W / res)), 10)
    nz = max(int(np.ceil(H / res)), 12)
    dx, dy, dz = L / nx, W / ny, H / nz
    xs = (np.arange(nx) + 0.5) * dx - L / 2
    ys = (np.arange(ny) + 0.5) * dy - W / 2
    zs = (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    # ---- 体内隐式场 ----
    # 2 视角（正侧+前侧）：用超椭圆截面放样。两视角剪影的可视外壳是长方体
    # 截面（侧视 X 范围 × 前视 Y 范围），渲染出"面包箱"躯干；超椭圆放样逐
    # 高度层取两侧剪影的各前景段，组合成 (|X-cx|/A)^e + (|Y-cy|/B)^e <= 1 的
    # 圆滑截面，投影轮廓与照片剪影逐一吻合，截面自然圆润且四肢各自分开。
    # ≥3 视角：用剪影可视外壳（smooth-min SDF 交集），多视角约束已足够定形，
    # smooth-min 仅用于消去多视角交界处的棱角。
    from scipy.ndimage import map_coordinates
    side_v = next((v for v in views if v["kind"] == "side" and
                   abs(np.sin(np.deg2rad(v["theta"]))) > 0.7), None)
    front_v = next((v for v in views if v["kind"] == "side" and
                    abs(np.cos(np.deg2rad(v["theta"]))) > 0.7), None)
    if len(views) == 2 and side_v is not None and front_v is not None:
        F = _elliptical_field(X, Y, zs, side_v, front_v)
    else:
        F = _visual_hull_field(X, Y, Z, views, map_coordinates)
    if (F > 0).sum() < 500:
        raise ValueError("重建点云过少，请补充视角或提高照片清晰度")

    # ---- 等值面提取（Marching Cubes）：亚体素精度的连续曲面 ----
    # 首尾各补一层"外部"体素，让羊蹄底部与背顶闭合，避免底面/顶面开口
    F = np.pad(F, ((0, 0), (0, 0), (1, 1)), mode="constant",
               constant_values=-2.0)
    org = np.array([xs[0], ys[0], zs[0] - dz], np.float32)
    # 对隐式场做高斯平滑：逐行剪影的毛尖抖动得到连续体表
    from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
    from skimage import measure
    # 沿高度方向做闭运算：腿是竖直结构，照片里被毛被/高光断开时这一层截面
    # 会缺失，闭运算把"上方躯干、下方腿"之间的竖向空档接上，四肢因此与
    # 躯干连成一体；只在有上下两块实体夹住的空档里补，不向外扩张轮廓。
    # 窗口缩至 5 层，避免过重的 Z 向拖尾造成水平层状条纹伪影。
    F = minimum_filter(maximum_filter(F, size=(1, 1, 5)), size=(1, 1, 5))
    # σ=1.5 各向同性平滑：消除体素量化台阶与剪影边界锯齿，同时保留肌纤维
    # 与羊角等细节；σ 过大会产生水平带状条纹并糊掉细结构。
    F = gaussian_filter(F, 1.5)
    verts, _faces, _vn, _val = measure.marching_cubes(
        F, level=0.0, spacing=(dx, dy, dz))
    if len(verts) < 400:
        raise ValueError("重建点云过少，请补充视角或提高照片清晰度")
    pts = verts.astype(np.float32) + org

    # 法向稍后在清理后的点上由距离场梯度重取样
    gx, gy, gz = np.gradient(F, dx, dy, dz)

    # ---- 真实照片纹理（多视角平均） ----
    acc = np.zeros((len(pts), 3), np.float32)
    ccnt = np.zeros(len(pts), np.int16)
    for v in views:
        h, w = v["mask"].shape[:2]
        if v["kind"] == "side":
            th = np.deg2rad(v["theta"])
            xc = -pts[:, 0] * np.sin(th) + pts[:, 1] * np.cos(th)
            u = v["cu"] + xc * v["s"]
            vv = v["vg"] - pts[:, 2] * v["s"]
        else:
            phi = v["phi"]
            u = v["cu"] + v["s"] * (pts[:, 0] * np.cos(phi) -
                                    pts[:, 1] * np.sin(phi))
            vv = v["cv"] + v["s"] * (pts[:, 0] * np.sin(phi) +
                                     pts[:, 1] * np.cos(phi))
        ok = (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
        if not ok.any():
            continue
        i2 = np.where(ok)[0]
        uu = u[i2].astype(np.int32)
        vvi = vv[i2].astype(np.int32)
        good = v["mask"][vvi, uu] > 0
        i2, uu, vvi = i2[good], uu[good], vvi[good]
        if i2.size:
            acc[i2] += v["img"][vvi, uu][:, ::-1]
            ccnt[i2] += 1
    C = np.where(ccnt[:, None] > 0, acc / np.maximum(ccnt[:, None], 1),
                 np.array([206, 202, 194], np.float32))

    # ---- 清理（连通域 + 统计离群点）：在全量点上做，细腿/蹄不致因稀疏被误删 ----
    pts, C = _clean_cloud(pts, C, res)
    if len(pts) < 400:
        raise ValueError("重建点云过少，请补充视角或提高照片清晰度")
    # 清理后均匀下采样，控制前端渲染规模
    if len(pts) > 60000:
        rng0 = np.random.default_rng(seed)
        sel = rng0.choice(len(pts), 60000, replace=False)
        pts, C = pts[sel], C[sel]
    gi = ((pts - org) / np.array([dx, dy, dz], np.float32)).T
    nrm = -np.stack([map_coordinates(gx, gi, order=1, mode="nearest"),
                     map_coordinates(gy, gi, order=1, mode="nearest"),
                     map_coordinates(gz, gi, order=1, mode="nearest")], 1)
    nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6)

    # ---- 体轴几何（腹部线/头端朝向/头端占比）：供去毛与部位划分共用 ----
    belly, head_sign, head_frac = 0.45 * H, 1, 0.32
    for v in views:                      # 优先用侧视照片剪影实测
        if v["kind"] == "side" and abs(np.sin(np.deg2rad(v["theta"]))) > 0.7:
            belly = _belly_from_mask(v["mask"], v["s"], v["vg"], H)
            head_sign = _head_sign_from_mask(v["mask"])
            head_frac = _head_frac_from_mask(v["mask"], v["s"], L, head_sign)
            break

    # ---- 被毛处理 ----
    # coat="skin"   无皮毛：沿法向内移皮下脂肪厚度 + 肌纤维纹理，露出肌肉群
    # coat="fleece" 有皮毛：沿法向外移毛被厚度 + 毛丛噪声，保留照片真实毛色
    rng = np.random.default_rng(seed)
    if coat == "skin":
        pts, nrm = _furless_surface(pts, nrm, H, L, belly, head_sign, head_frac, rng)
        C = _muscle_color(pts, H, L, belly, head_sign, head_frac, rng) * 255.0
    else:
        pts = _fleece_fluff(pts, nrm, H, L, belly, head_sign, head_frac, rng)

    # ---- 部位划分与配色 ----
    labels, belly = _assign_parts(pts, H, belly, head_sign, head_frac)
    part_rgb = np.array([PART_COLORS_RGB[l] for l in labels], np.uint8)
    cloud = np.concatenate([pts, part_rgb.astype(np.float32)], 1).astype(np.float32)
    for pv in per_view:
        pv["n_points"] = int(len(cloud))
    return {
        "cloud": cloud,
        "normals": nrm,
        "texture_colors": np.clip(C, 0, 255).astype(np.uint8),
        "part_rgb": part_rgb,
        "per_view": per_view,
        "stats": {"n_views": len(views),
                  "raw_points": int(len(pts) * max(len(views), 1)),
                  "fused_points": int(len(cloud)),
                  "coat": coat,
                  "model": "多视角剪影重建（真实照片轮廓，无模板）",
                  "body_len_m": round(L, 3),
                  "body_width_m": round(W_body, 3),
                  "body_height_m": round(H, 3),
                  "belly_m": round(belly, 3),
                  "voxel_m": round(res, 4),
                  "part_counts": {PART_LABELS[k]: int((labels == k).sum())
                                  for k in PART_LABELS}},
    }


# =========================================================
# 4) 渲染预览（Z-Buffer 泼溅 + 光照，输出 PNG）
# =========================================================
def render_preview(cloud, normals=None, elev=10, azim=-28, size=(900, 720),
                   splat_r=None):
    """彩色点云 → PNG（Z-Buffer 泼溅渲染 + 兰伯特光照）。

    与散点图相比：每个点按深度做遮挡测试并泼溅成小圆盘，
    得到连续实心表面；再按法向做光照，呈现羊体起伏与体积感，
    避免稀疏点带来的"颗粒模糊"观感。
    """
    pts = cloud[:, :3].astype(np.float32)
    rgb = np.clip(cloud[:, 3:6].astype(np.float32) / 255.0, 0, 1)
    if len(pts) == 0:
        raise ValueError("空点云")
    p = pts - (pts.max(0) + pts.min(0)) / 2.0

    a, e = np.radians(azim), np.radians(elev)
    ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    # 绕 Z 轴方位旋转 → 绕 X 轴俯仰：得到屏幕(x,y)与相机深度
    x1 = ca * p[:, 0] - sa * p[:, 1]
    y1 = sa * p[:, 0] + ca * p[:, 1]
    z1 = p[:, 2]
    sx, sy = x1, z1 * ce - y1 * se
    depth = y1 * ce + z1 * se                     # 越大越远

    if normals is not None and len(normals) == len(pts):
        n = normals.astype(np.float32)
        nx = ca * n[:, 0] - sa * n[:, 1]
        ny = sa * n[:, 0] + ca * n[:, 1]
        nz = n[:, 2]
        vnx, vny, vnd = nx, nz * ce - ny * se, ny * ce + nz * se
        nlen = np.linalg.norm(np.stack([vnx, vny, vnd], 1), axis=1) + 1e-8
        vnx, vny, vnd = vnx / nlen, vny / nlen, vnd / nlen
        # 光来自左上前方（视空间），双面光照（背面也受光，避免死黑）；
        # 无毛皮肤为弱高光组织：以漫反射为主，仅留极轻镜面，避免塑料感
        L = np.array([-0.42, 0.62, -0.66], np.float32)
        L /= np.linalg.norm(L)
        lam = np.abs(vnx * L[0] + vny * L[1] + vnd * L[2])
        shade = 0.42 + 0.68 * lam
        spec = 0.07 * lam ** 8
    else:
        shade = np.full(len(pts), 0.92, np.float32)
        spec = np.zeros(len(pts), np.float32)

    # 深度雾化：远处略微融入背景，增强空间层次
    dn = (depth - depth.min()) / (np.ptp(depth) + 1e-8)
    cols = (rgb * (shade[:, None]) + spec[:, None]) * (1 - 0.12 * dn[:, None])

    W, H = size
    W, H = int(W * 1.6), int(H * 1.6)             # 超采样，边缘更平滑
    span = max(np.ptp(sx), np.ptp(sy), 1e-6)
    k = min(W, H) * 0.84 / span
    px = (sx - (sx.max() + sx.min()) / 2) * k + W / 2
    py = H / 2 - (sy - (sy.max() + sy.min()) / 2) * k

    # 背景竖向渐变
    bg = np.linspace(0.055, 0.105, H, dtype=np.float32)[:, None, None]
    bg_canvas = np.repeat(np.repeat(bg, W, 1), 3, 2)
    pxi, pyi = np.round(px).astype(np.int32), np.round(py).astype(np.int32)

    def _splat(r):
        """Z-Buffer 泼溅：近者胜出，返回深度缓冲与画布"""
        offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                if dy * dy + dx * dx <= r * r]
        zbuf = np.full((H, W), np.inf, np.float32)
        canvas = bg_canvas.copy()
        for dy, dx in offs:
            xs, ys = pxi + dx, pyi + dy
            m = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            xs, ys = xs[m], ys[m]
            d, c = depth[m], cols[m]
            better = d < zbuf[ys, xs]
            if not better.any():
                continue
            xs, ys, d, c = xs[better], ys[better], d[better], c[better]
            zbuf[ys, xs] = d
            canvas[ys, xs] = c
        return zbuf, canvas

    if splat_r is not None:
        zbuf, canvas = _splat(int(splat_r))
    else:
        # 半径自适应：先按"投影面积/点数"估初值，再检测实心区内的空洞并加大半径，
        # 直到表面致密。固定小半径会在点距大或侧面掠射处留下空洞，
        # 视觉上正是"砂粒感、模糊失真"的元凶。
        zb, _ = _splat(1)
        alpha = (zb < np.inf).astype(np.uint8)
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n_lab, _, st, _ = cv2.connectedComponentsWithStats(alpha, 8)
        area = int(st[1:, cv2.CC_STAT_AREA].max()) if n_lab > 1 else int(alpha.sum())
        r = int(np.clip(np.ceil(np.sqrt(max(area, 1) / (np.pi * len(pts))) * 1.3), 1, 6))
        zbuf, canvas = _splat(r)
        for _ in range(5):
            alpha = (zbuf < np.inf).astype(np.uint8)
            alpha = cv2.morphologyEx(
                alpha, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 5, 2 * r + 5)))
            filled = _fill_holes(alpha * 255) > 0
            holes = int((filled & (zbuf == np.inf)).sum())
            if holes <= 0.0015 * max(int(filled.sum()), 1) or r >= 6:
                break
            r += 1
            zbuf, canvas = _splat(r)

    img = np.clip(canvas[:, :, ::-1] * 255, 0, 255).astype(np.uint8)   # RGB→BGR
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)         # 降采样抗锯齿
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _thumb_b64(img_bgr, width=160):
    """生成 JPEG 缩略图 base64（供前端展示修正后的照片）"""
    import base64
    h, w = img_bgr.shape[:2]
    t = cv2.resize(img_bgr, (width, max(1, int(h * width / w))),
                   interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def decode_upload(file_bytes):
    """上传文件字节 → BGR 图像。

    用 PIL 解码并按 EXIF Orientation 自动转正（手机竖拍照片常带旋转标记，
    直接 cv2.imdecode 会得到横躺图像），统一转为 BGR 供 cv2 处理。
    """
    from PIL import ImageOps
    pil = Image.open(io.BytesIO(file_bytes))
    fixed = ImageOps.exif_transpose(pil)          # EXIF 方向自动转正
    rgb = np.array(fixed.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
