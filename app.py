# -*- coding: utf-8 -*-
"""
祁小羊 · 智能体 —— Web 服务后端（Flask）
=========================================================
提供前端网页服务与所有模型功能的 API 接口，支持通过 IP 地址访问。

架构总览
-----------------------------------------------------------------
  前端 index.html  ←→  Flask 后端 app.py  ←→  src/agent.py 智能体内核
                                                    │
                        ┌───────────────────────────┼───────────────────────────┐
                        │                           │                           │
                 感知/认知/规划层              执行层（技能工具）             记忆/反思/可观测层
                 意图识别·槽位抽取              9大业务模块 + 2个系统技能      会话记忆·长期事实·Trace

API 路由总览
-----------------------------------------------------------------
  | 路由                         | 方法 | 功能                       |
  |------------------------------|------|----------------------------|
  | /                            | GET  | 前端网页                   |
  | /api/info                    | GET  | 智能体元信息               |
  | /api/agent/chat              | POST | 智能体统一对话（规划+工具）|
  | /api/agent/profile           | GET  | 角色设定与建设标准         |
  | /api/agent/skills            | GET  | 技能注册表                 |
  | /api/agent/status            | GET  | 智能体运行状态             |
  | /api/agent/memory            | GET/POST/DELETE | 长期记忆读写     |
  | /api/agent/trace             | GET  | 智能体运行轨迹             |
  | /api/health                  | GET  | 服务与智能体健康检查       |
  | /api/qa                      | POST | 知识问答（DeepSeek+本地）  |
  | /api/milk                    | POST | 产奶分析（FPCM/评分/曲线）   |
  | /api/breed                   | POST | 品种识别（上传图片）       |
  | /api/behavior                | POST | 行为分析（加速度序列）     |
  | /api/breeding                | POST | 育种指数估计               |
  | /api/body                    | POST | 体尺参数估计               |
  | /api/experiment/run          | POST | 启动A/B对比实验            |
  | /api/experiment/results      | GET  | 获取实验结果报告           |
  | /api/experiment/status       | GET  | 检查实验结果是否可用       |
  | /api/experiment/metrics      | GET  | 获取指标对比CSV数据        |
  | /api/train/run               | POST | 启动模型训练              |
  | /api/train/status            | GET  | 训练进度与日志尾部        |
  | /api/train/stop              | POST | 终止训练子进程            |
  | /api/deepseek/config         | GET/POST | DeepSeek配置读写     |
  | /api/deepseek/test           | POST | 测试DeepSeek连接           |
  | /api/pipeline/status         | GET  | 检查数据集是否已构建       |
  | /api/pipeline/run            | POST | 启动数据流水线             |
  | /api/models                  | GET  | 列出已训练模型文件         |

启动方式：
  python app.py                 # 默认 0.0.0.0:5000（全网卡可访问）
  python app.py --port 8080    # 指定端口
  python app.py --debug         # 调试模式（代码修改自动重载）

技术支持：甘肃农业大学信息科学技术学院
"""
import argparse
import json
import logging
import os

# torch 与 numpy/mkl 共存时的 OpenMP 运行时冲突规避（须在加载任何计算库前设置）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# TensorFlow 可选导入：云端（Render/Zeabur 免费层）内存有限，TF 装不上或装得起运行不了，
# 所以做条件导入——TF 不可用时 _TF_AVAILABLE=False，相关 API 降级返回友好提示，其余功能正常。
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
_TF_AVAILABLE = False
try:
    import tensorflow as tf
    _TF_AVAILABLE = True
except ImportError:
    tf = None
    logger_early = logging.getLogger("qxy")
    logger_early.warning("TensorFlow 不可用（未安装或云端内存不足），AI 识别功能将降级")

from flask import Flask, request, jsonify, send_file, Response, redirect, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename

import config as C

# 创建 Flask 应用实例
# static_folder=None：禁用默认静态文件目录，改为手动路由（见下方 static_files）
app = Flask(__name__, static_folder=None)

# ===== 安全加固 =====
# SECRET_KEY：必须从环境变量读；若未设置，开发期用随机值（每次重启会话失效），
# 生产部署（设置 QXY_PRODUCTION=1）时强制要求显式提供，否则启动失败
if os.environ.get("QXY_SECRET_KEY"):
    app.config["SECRET_KEY"] = os.environ["QXY_SECRET_KEY"]
else:
    if os.environ.get("QXY_PRODUCTION"):
        raise RuntimeError("生产环境必须设置 QXY_SECRET_KEY 环境变量")
    import secrets
    app.config["SECRET_KEY"] = secrets.token_urlsafe(32)

# CORS：开发期（默认）允许 localhost；生产部署通过 QXY_CORS_ORIGINS 指定
# 用逗号分隔多个允许的 origin，例如：QXY_CORS_ORIGINS="https://farm.example.com,http://192.168.0.*"
_cors_origins_env = os.environ.get("QXY_CORS_ORIGINS", "")
if _cors_origins_env:
    _cors_origins = [x.strip() for x in _cors_origins_env.split(",") if x.strip()]
    CORS(app, origins=_cors_origins)
else:
    CORS(app, resources={r"/api/*": {"origins": "*"}},  # 开发期 /api 全开
         supports_credentials=True)

# 统一错误日志器：traceback 只进日志，不返回客户端
logger = logging.getLogger("qxy")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)


def _err(msg, status=500):
    """统一的 500 响应：服务端记完整堆栈，客户端只拿简短业务错误。"""
    logger.exception(msg)
    return jsonify({"error": "服务器内部错误，请稍后重试", "code": "INTERNAL_ERROR"}), status


# ======================== 页面服务 ========================
@app.route("/")
def index():
    """根路由：返回前端网页 index.html。

    返回
    ----
    Flask Response: index.html 文件内容（Content-Type: text/html）

    推理逻辑
    --------
    用户在浏览器输入 http://<IP>:<port>/ 时触发此路由，
    Flask 从项目根目录读取 index.html 并作为 HTTP 响应返回。
    前端页面加载后，通过 JavaScript fetch() 调用各 /api/* 接口。
    """
    resp = send_file(str(C.ROOT_DIR / "index.html"))
    # 禁用缓存，保证前端改动（如视角分发逻辑）立即生效，避免用户拿到旧版页面
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.route("/<path:path>")
def static_files(path):
    """静态文件路由：处理前端可能请求的辅助资源。

    参数
    ----
    path : str
        URL 中根路径之后的路径（如 css/style.css、js/app.js）。
        当前前端为单文件 HTML，此路由主要做兜底处理。

    返回
    ----
    若文件存在 → 返回文件内容
    若文件不存在 → 返回 404

    推理逻辑
    --------
    Flask 默认 static_folder 已被禁用（设为 None），
    此路由手动将 URL 路径映射到项目根目录下的文件系统路径，
    确保前端引用的任何本地资源都能被正确服务。
    """
    fp = C.ROOT_DIR / path
    if fp.is_file():
        return send_file(str(fp))
    return ("Not Found", 404)


# ======================== API：系统信息 ========================
@app.route("/api/info")
def api_info():
    """返回模型与系统元信息。

    无请求参数。

    返回（JSON）
    -----------
    {
      "model_name":     模型名称（"祁小羊 · 智能体"），
      "tech_support":   技术支持单位，
      "breed_classes":   品种识别类别列表（5类），
      "behavior_classes":行为类别列表（5类），
      "keypoint_names":  10项体尺关键点名称列表，
      "dataset_spec":    数据集规格（82只羊/357点云/10关键点），
      "split_ratio":     数据划分比例（train70/val20/test10）
    }

    推理逻辑
    --------
    前端页面加载时首先调用此接口，获取模型名称、分类体系等全局信息，
    用于渲染页面标题和各功能模块的选项列表。数据全部来自 config.py 的常量定义。
    """
    return jsonify({
        "model_name": C.MODEL_NAME,
        "tech_support": C.TECH_SUPPORT,
        "breed_classes": C.BREED_CLASSES,
        "behavior_classes": C.BEHAVIOR_CLASSES,
        "keypoint_names": C.KEYPOINT_NAMES,
        "dataset_spec": C.DATASET_SPEC,
        "split_ratio": C.DATASET_META["split_ratio"],
        "agent": {
            "name": C.AGENT_NAME,
            "full_name": C.AGENT_FULL_NAME,
            "version": C.AGENT_VERSION,
            "tagline": C.AGENT_TAGLINE,
            "motto": C.AGENT_MOTTO,
        },
    })


# ======================== API：智能体内核 ========================
@app.route("/api/agent/profile")
def api_agent_profile():
    """智能体档案：角色设定、建设标准映射与技能清单。"""
    from src import agent
    return jsonify(agent.profile())


@app.route("/api/agent/skills")
def api_agent_skills():
    """技能注册表与智能体建设标准。"""
    from src import agent
    return jsonify({"skills": agent.skills(), "standards": agent.AGENT_STANDARDS})


@app.route("/api/agent/role", methods=["GET", "POST"])
def api_agent_role():
    """角色管理：GET 读取当前角色与全部角色元信息；POST 设置角色。

    POST 体：{"role_id": "manager|researcher|herder"}
    """
    from src import agent
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        rid = (data.get("role_id") or "").strip()
        if not rid:
            return jsonify({"error": "role_id 不能为空"}), 400
        role = agent.set_role(rid)
        if role is None:
            return jsonify({"error": f"未知角色 {rid}"}), 404
    role = agent.get_role()
    return jsonify({
        "role": {
            "id": role["id"], "name": role["name"], "emoji": role["emoji"],
            "tagline": role["tagline"], "description": role["description"],
            "focus_modules": role.get("focus_modules", {}),
            "recommended_skills": role.get("recommended_skills", []),
            "modules": sorted(role.get("modules", [])),
        },
        "all_roles": agent.all_roles(),
        "welcome": role.get("welcome", ""),
    })


@app.route("/api/agent/custom-skills", methods=["GET", "POST"])
def api_agent_custom_skills():
    """自定义技能 CRUD。

    GET：列出全部自定义技能（可带 ?skill_id= 查看单个）
    POST：创建自定义技能
    """
    from src import agent
    if request.method == "GET":
        sid = request.args.get("skill_id", "").strip()
        if sid:
            s = agent.get_custom_skill(sid)
            if not s:
                return jsonify({"error": "技能不存在"}), 404
            return jsonify({"skill": s})
        skills = agent.list_custom_skills()
        return jsonify({"skills": skills, "total": len(skills)})

    data = request.get_json(silent=True) or {}
    ok_or_skill, errors_or_none = agent.create_custom_skill(data)
    if errors_or_none:
        return jsonify({"error": "创建失败", "details": errors_or_none}), 400
    return jsonify({"skill": ok_or_skill, "ok": True}), 201


@app.route("/api/agent/custom-skills/<skill_id>", methods=["PUT", "DELETE", "GET"])
def api_agent_custom_skill_item(skill_id):
    """单个自定义技能：PUT 更新 / DELETE 删除 / GET 详情"""
    from src import agent
    if request.method == "GET":
        s = agent.get_custom_skill(skill_id)
        if not s:
            return jsonify({"error": "技能不存在"}), 404
        return jsonify({"skill": s})
    if request.method == "DELETE":
        ok, err = agent.delete_custom_skill(skill_id)
        if not ok:
            return jsonify({"error": err}), 404
        return jsonify({"ok": True})
    # PUT
    data = request.get_json(silent=True) or {}
    s, errors = agent.update_custom_skill(skill_id, data)
    if errors:
        return jsonify({"error": "更新失败", "details": errors}), 400
    return jsonify({"skill": s, "ok": True})


@app.route("/api/agent/status")
def api_agent_status():
    """智能体运行状态：模型可用性、大模型连接、记忆规模、运行时长。"""
    from src import agent
    return jsonify(agent.agent_status())


@app.route("/api/agent/chat", methods=["POST"])
def api_agent_chat():
    """智能体统一对话入口。

    请求体：{"message": "评估育种指数：日增重280，体长84.8，胸围99.4",
             "session_id": "浏览器会话ID（可选）"}
    返回：回复、意图、计划、工具调用、来源、置信度、动作建议。
    """
    from src import agent
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")
    session_id = str(data.get("session_id") or "default")[:64]
    if not isinstance(message, str):
        return jsonify({"error": "message 必须是字符串"}), 400
    if len(message) > 2000:
        return jsonify({"error": "message 过长（上限 2000 字）"}), 400
    try:
        result = agent.chat(message, session_id)
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500


@app.route("/api/agent/memory", methods=["GET", "POST", "DELETE"])
def api_agent_memory():
    """长期记忆读写：GET 查看、POST 新增、DELETE 清空。"""
    from src import agent
    if request.method == "GET":
        return jsonify(agent.memory_overview(request.args.get("session_id")))
    if request.method == "POST":
        data = request.get_json(force=True)
        text = (data.get("text") or "").strip()
        if not text:
            return jsonify({"error": "text 不能为空"}), 400
        agent.add_fact(text)
        return jsonify({"success": True, "facts": agent.list_facts()})
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id") or request.args.get("session_id")
    agent.clear_memory(session_id)
    return jsonify({"success": True})


@app.route("/api/agent/trace")
def api_agent_trace():
    """智能体运行轨迹（最近 N 条，默认 20）。"""
    from src import agent
    try:
        limit = min(200, max(1, int(request.args.get("limit", 20))))
    except ValueError:
        limit = 20
    return jsonify({"traces": agent.recent_traces(limit)})


@app.route("/api/health")
def api_health():
    """健康检查：Web 服务、智能体与模型可用性（供监控探活）。"""
    from src import agent
    try:
        st = agent.agent_status()
        return jsonify({"status": "ok",
                        "agent": st["agent"]["full_name"],
                        "version": st["agent"]["version"],
                        "uptime_sec": st["uptime_sec"],
                        "llm_connected": st["llm_connected"],
                        "models": st["models"]})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500


# ======================== API：知识问答 ========================
@app.route("/api/qa", methods=["POST"])
def api_qa():
    """知识问答接口：调用 DeepSeek API 或降级至本地知识库。

    请求体（JSON）
    --------------
    {
      "question": "祁连藏羊冬季如何补饲？"  # 用户提问文本
    }

    返回（JSON）
    -----------
    成功: {"answer": "回答文本...", "source": "deepseek_or_local"}
    失败: {"error": "错误信息"}, 500

    推理逻辑
    --------
    1. 从请求体提取用户问题文本。
    2. 调用 src.deepseek_qa.ask() 统一入口：
       - 若已配置 DeepSeek API Key → 调用 DeepSeek 大模型回答
       - 若未配置或调用失败 → 降级至本地祁连藏羊知识库（7条领域知识）
    3. 返回回答文本与来源标记，前端据此显示不同提示。
    """
    data = request.get_json(force=True)
    question = data.get("question", "")
    try:
        from src.deepseek_qa import ask
        result = ask(question)
        return jsonify({
            "answer": result.get("answer", ""),
            "source": result.get("source", ""),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：生产链（健康/饲喂/繁殖/生长/草场/溯源） ========================
@app.route("/api/animals", methods=["GET", "POST"])
def api_animals():
    """个体档案：GET 列表；POST 新增/更新（animal_id 为主键）。

    字段口径与「羊只性能测定 · 数据采集」一致：既接受中文档案字段
    （牧场名/个体号/免疫耳号/品种/出生地/年度/性别/年龄/被毛颜色…），
    也接受对应的库字段名。
    """
    try:
        from src import livestock_store as LS
        if request.method == "GET":
            limit = int(request.args.get("limit", 200))
            offset = int(request.args.get("offset", 0))
            if request.args.get("meta_only"):
                # 只要元信息，不返回 item 列表（避免 metadata 就几 KB 膨胀）
                total = LS.list_animals(limit=1, offset=0, as_dict=True)["total"]
                return jsonify({"ok": True, "total": total,
                                "limit": limit, "offset": offset})
            return jsonify({"ok": True, **LS.list_animals(limit, offset, as_dict=True)})
        d = request.get_json(force=True) or {}
        fields = {}
        for k, v in d.items():
            col = PROD_ANIMAL_FIELDS.get(k)
            if col is None and k in PROD_ANIMAL_FIELDS.values():
                col = k
            if col is None:
                continue
            if col == "age":
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
            fields[col] = v
        aid = str(fields.pop("animal_id", "") or "").strip()
        if not aid:
            return jsonify({"ok": False, "error": "缺少 animal_id"}), 400
        LS.upsert_animal(aid, **fields)
        return jsonify({"ok": True, "animal": LS.get_animal(aid)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/animals/<animal_id>", methods=["GET"])
def api_animal_detail(animal_id):
    """个体档案详情（含年龄与近期事件）。"""
    try:
        from src import livestock_store as LS
        a = LS.get_animal(animal_id)
        if not a:
            return jsonify({"ok": False, "error": "个体不存在"}), 404
        return jsonify({"ok": True, "animal": a, "age_days": LS.age_days(a),
                        "events": LS.events(animal_id, 20)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/observations", methods=["POST"])
def api_observations():
    """写入时序观测：{animal_id, ts?, temp?, activity?, intake?, bcs?, 体尺中文名...}

    体尺字段（毛辫长/体重/体高/体斜长/胸围/腹围/胸深/胸宽/管围/尻宽）
    与「数据采集」同名同单位，并沿用同一套 REAL_RANGES 合理范围校验。
    """
    try:
        from src import livestock_store as LS
        d = request.get_json(force=True) or {}
        aid = str(d.get("animal_id") or "").strip()
        if not aid:
            return jsonify({"ok": False, "error": "缺少 animal_id"}), 400
        metrics, bad = {}, []
        for k, v in d.items():
            if k in ("animal_id", "ts") or v is None or v == "":
                continue
            col = k if k in LS.METRICS else PROD_MEASURE_FIELDS.get(k)
            if not col:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                bad.append(f"{k} 非数值")
                continue
            rng = PROD_MEASURE_RANGES.get(k)
            if rng and not (rng[0] <= fv <= rng[1]):
                bad.append(f"{k}={fv} 超出合理范围[{rng[0]},{rng[1]}]")
                continue
            metrics[col] = fv
        if bad:
            return jsonify({"ok": False, "error": "；".join(bad)}), 400
        return jsonify(LS.add_observation(aid, d.get("ts"), **metrics))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


# ---------------- 生产链：批量 / 模板 / PDA 上传 ----------------
PROD_UPLOAD_SUBDIR = Path("uploads") / "production"
PDA_INCOMING_SUBDIR = Path("pda") / "incoming"


def _save_prod_upload(raw: bytes, filename: str, source: str) -> str:
    """保存原始上传文件到 data/uploads/production，返回 data 下相对路径。"""
    folder = Path(C.DATA_DIR) / PROD_UPLOAD_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = Path(filename).suffix.lower()
    stem = Path(secure_filename(filename) or "").stem
    if not stem or stem == suffix.lstrip("."):
        stem = "upload"
    dest = folder / f"{stamp}_{source}_{stem}{suffix}"
    dest.write_bytes(raw)
    return dest.relative_to(C.DATA_DIR).as_posix()


@app.route("/api/prod/template")
def api_prod_template():
    """下载生产链标准导入模板（CSV，UTF-8 BOM）。"""
    from src import prod_import as PI
    return Response(
        PI.build_template_csv(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=production_upload_template.csv"})


@app.route("/api/prod/upload", methods=["POST"])
def api_prod_upload():
    """批量 / 模板 / PDA 文件上传（multipart）。

    form 字段：file（必填）、mode=batch|template|pda、device_id（PDA 可选）
    原始文件保存到 data/uploads/production/，解析后写入 livestock.db。
    """
    try:
        from src import prod_import as PI
        mode = (request.form.get("mode") or "batch").strip()
        if mode not in ("batch", "template", "pda"):
            mode = "batch"
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"ok": False, "error": "请选择要上传的文件"}), 400
        raw = f.read()
        if not raw:
            return jsonify({"ok": False, "error": "文件为空"}), 400
        saved = _save_prod_upload(raw, f.filename, mode)
        try:
            records, columns = PI.read_table(raw, f.filename)
        except Exception as e:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"文件解析失败：{e}",
                            "saved_file": saved}), 400
        if mode == "template":
            err = PI.validate_template_header(columns)
            if err:
                return jsonify({"ok": False, "error": err, "saved_file": saved}), 400
        if not records:
            return jsonify({"ok": False, "error": "文件没有数据行", "saved_file": saved}), 400
        res = PI.import_records(records, source=mode)
        res.update({"saved_file": saved, "filename": f.filename,
                    "device_id": (request.form.get("device_id") or "").strip() or None})
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pda/ping")
def api_pda_ping():
    """PDA 设备连通性探测与接口说明（保留的硬件对接入口）。"""
    return jsonify({
        "ok": True,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "upload_url": request.host_url.rstrip("/") + "/api/pda/upload",
        "resource_upload_url": request.host_url.rstrip("/") + "/api/pda/resource/upload",
        "method": "POST",
        "content_type": "application/json",
        "fields": ["device_id", "token(可选)", "records[]"],
        "record_fields": ["个体号", "观测时间", "体温", "活动量", "采食量", "体况评分", "体重"],
        "token_required": bool(os.environ.get("PDA_UPLOAD_TOKEN", "").strip()),
    })


@app.route("/api/pda/upload", methods=["POST"])
def api_pda_upload():
    """PDA 硬件直传接口（JSON）。

    请求体：{"device_id":"PDA-01", "records":[{个体号, 观测时间, 体温, ...}]}
    可选令牌：环境变量 PDA_UPLOAD_TOKEN，对应请求头 X-PDA-Token 或 body.token。
    收到后原样归档到 data/pda/incoming/，再写入 livestock.db。
    """
    try:
        from src import prod_import as PI
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify({"ok": False, "error": "请求体需为 JSON 对象"}), 400
        expected = os.environ.get("PDA_UPLOAD_TOKEN", "").strip()
        if expected:
            token = request.headers.get("X-PDA-Token") or d.get("token")
            if token != expected:
                return jsonify({"ok": False, "error": "PDA 令牌无效"}), 401
        device_id = str(d.get("device_id") or "PDA").strip()[:64] or "PDA"
        records = d.get("records") or d.get("data")
        if records is None:
            records = [d]
        if not isinstance(records, list):
            return jsonify({"ok": False, "error": "records 需为数组"}), 400
        folder = Path(C.DATA_DIR) / PDA_INCOMING_SUBDIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_device = secure_filename(device_id) or "PDA"
        dest = folder / f"{stamp}_{safe_device}.json"
        dest.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        res = PI.import_records([r for r in records if isinstance(r, dict)], source="pda")
        res.update({"device_id": device_id,
                    "saved_file": dest.relative_to(C.DATA_DIR).as_posix(),
                    "received_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/health/assess", methods=["POST"])
def api_health_assess():
    """健康预警：{animal_id} 或 {recent:[...], baseline:{...}}"""
    try:
        from src import health as H
        d = request.get_json(force=True) or {}
        return jsonify(H.assess(d.get("animal_id"), d.get("recent"), d.get("baseline")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/health/scan", methods=["POST"])
def api_health_scan():
    """扫描全部在群个体并落库告警。"""
    try:
        from src import health as H
        d = request.get_json(silent=True) or {}
        return jsonify({"ok": True, "scanned": H.run_scan(bool(d.get("persist", True)))})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/health/overview")
def api_health_overview():
    """群体健康总览：分层计数与个体风险列表（关联羊只性能数据采集记录）。"""
    try:
        from src import health as H
        return jsonify(H.overview())
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/health/trend/<animal_id>")
def api_health_trend(animal_id):
    """个体近 N 天体温/活动量/采食量/体重/体况趋势。"""
    try:
        from src import health as H
        days = int(request.args.get("days", 14))
        return jsonify(H.trend(animal_id, days))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/health/triage", methods=["POST"])
def api_health_triage():
    """症状自查：{symptoms:[...], temp?, duration_days?} → 分级处置建议。"""
    try:
        from src import health as H
        d = request.get_json(force=True) or {}
        temp = d.get("temp")
        try:
            temp = float(temp) if temp not in (None, "") else None
        except (TypeError, ValueError):
            temp = None
        days = d.get("duration_days")
        try:
            days = float(days) if days not in (None, "") else None
        except (TypeError, ValueError):
            days = None
        return jsonify(H.triage(d.get("symptoms"), temp, days))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/feeding/plan", methods=["POST"])
def api_feeding_plan():
    """饲喂方案：{weight_kg, adg_kg, stage, lambs} → 最低成本日粮。"""
    try:
        from src import feeding as F
        d = request.get_json(force=True) or {}
        return jsonify(F.formulate(float(d.get("weight_kg", 45)),
                                   float(d.get("adg_kg", 0.15)),
                                   str(d.get("stage") or "growing"),
                                   int(d.get("lambs", 1))))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/repro/assess", methods=["POST"])
def api_repro_assess():
    """发情鉴定：{animal_id, hours?} 或 {series:[{ts,value},...]}"""
    try:
        from src import breeding as B
        d = request.get_json(force=True) or {}
        if d.get("series"):
            return jsonify(B.detect(d["series"]))
        return jsonify(B.assess(str(d.get("animal_id") or ""), int(d.get("hours", 72))))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/growth/forecast", methods=["POST"])
def api_growth_forecast():
    """生长预测：{animal_id, target_kg?} 或 {weights:[...], birth_date}"""
    try:
        from src import growth as G
        d = request.get_json(force=True) or {}
        target = float(d.get("target_kg", G.DEFAULT_TARGET_KG))
        if d.get("weights"):
            return jsonify(G.predict(d["weights"], d.get("birth_date"), target))
        return jsonify(G.assess(str(d.get("animal_id") or ""), target))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/growth/herd", methods=["GET"])
def api_growth_herd():
    """群体生长概览：直接读取生产链档案与体重观测。"""
    try:
        from src import growth as G
        target = float(request.args.get("target_kg", G.DEFAULT_TARGET_KG))
        return jsonify(G.herd(target))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


def _live_herd() -> dict:
    """从生产链读取在群个体数、有体重记录数与最近平均体重。"""
    from src import livestock_store as LS
    animals = LS.list_animals(limit=500)
    weights = []
    for a in animals:
        ws = LS.series(a["animal_id"], "weight", limit=1)
        if ws:
            weights.append(float(ws[-1]["value"]))
    return {"total": len(animals), "with_weight": len(weights),
            "avg_weight_kg": round(sum(weights) / len(weights), 1) if weights else None}


@app.route("/api/pasture/carrying", methods=["POST"])
def api_pasture_carrying():
    """草场载畜：{area_ha, yield_kg_dm_per_ha, utilization?, heads?, use_herd?}"""
    try:
        from src import pasture as P
        d = request.get_json(force=True) or {}
        use_herd = bool(d.get("use_herd", True))
        heads = int(d.get("heads") or 0)
        avg = float(d.get("avg_weight_kg") or 45)
        herd = None
        if use_herd:
            herd = _live_herd()
            if not heads:
                heads = herd["total"]
            if not d.get("avg_weight_kg") and herd["avg_weight_kg"]:
                avg = herd["avg_weight_kg"]
        res = P.carrying_capacity(
            float(d.get("area_ha", 0)), float(d.get("yield_kg_dm_per_ha", 0)),
            float(d.get("utilization", 0.5)), float(d.get("need_per_su_kg", 450)),
            avg, heads,
            int(d.get("graze_days", 150)), int(d.get("graze_per_paddock", 7)),
            int(d.get("rest_days", 30)))
        res["herd"] = herd
        res["herd_source"] = "livestock.db" if use_herd else "manual"
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


RESOURCE_UPLOAD_SUBDIR = Path("uploads") / "resource"


def _save_resource_upload(raw: bytes, filename: str, source: str) -> str:
    folder = Path(C.DATA_DIR) / RESOURCE_UPLOAD_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = Path(filename).suffix.lower()
    stem = Path(secure_filename(filename) or "").stem
    if not stem or stem == suffix.lstrip("."):
        stem = "upload"
    dest = folder / f"{stamp}_{source}_{stem}{suffix}"
    dest.write_bytes(raw)
    return dest.relative_to(C.DATA_DIR).as_posix()


@app.route("/api/resource/template")
def api_resource_template():
    """下载资源与经营导入模板：kind=weight|pasture。"""
    from src import resource_import as RI
    kind = (request.args.get("kind") or "weight").strip()
    if kind not in RI.KINDS:
        return jsonify({"ok": False, "error": "kind 需为 weight 或 pasture"}), 400
    name = "weight_upload_template.csv" if kind == "weight" else "pasture_upload_template.csv"
    return Response(
        RI.build_template(kind), mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={name}"})


@app.route("/api/resource/upload", methods=["POST"])
def api_resource_upload():
    """资源与经营文件上传：kind=weight|pasture，mode=batch|template|pda。"""
    try:
        from src import resource_import as RI
        kind = (request.form.get("kind") or "weight").strip()
        mode = (request.form.get("mode") or "batch").strip()
        if kind not in RI.KINDS:
            return jsonify({"ok": False, "error": "kind 需为 weight 或 pasture"}), 400
        if mode not in ("batch", "template", "pda"):
            mode = "batch"
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"ok": False, "error": "请选择要上传的文件"}), 400
        raw = f.read()
        if not raw:
            return jsonify({"ok": False, "error": "文件为空"}), 400
        saved = _save_resource_upload(raw, f.filename, f"{kind}_{mode}")
        try:
            records, columns = RI.load_table(raw, f.filename)
        except Exception as e:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"文件解析失败：{e}", "saved_file": saved}), 400
        if mode == "template":
            err = RI.validate_template(kind, columns)
            if err:
                return jsonify({"ok": False, "error": err, "saved_file": saved}), 400
        if not records:
            return jsonify({"ok": False, "error": "文件没有数据行", "saved_file": saved}), 400
        res = RI.import_records(kind, records, source=mode)
        res.update({"saved_file": saved, "filename": f.filename,
                    "device_id": (request.form.get("device_id") or "").strip() or None})
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pasture/records")
def api_pasture_records():
    """草场监测记录列表，供载畜核算引用。"""
    try:
        from src import pasture_store as PS
        limit = int(request.args.get("limit", 50))
        return jsonify({"ok": True, "items": PS.list_records(limit),
                        "latest": PS.latest_record()})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


PASTURE_INCOMING_SUBDIR = Path("pasture") / "incoming"


@app.route("/api/pasture/sensor/ping")
def api_pasture_sensor_ping():
    """草场传感器硬件接口探测与字段说明。"""
    return jsonify({
        "ok": True,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "upload_url": request.host_url.rstrip("/") + "/api/pasture/sensor/upload",
        "method": "POST",
        "content_type": "application/json",
        "fields": ["device_id", "plot", "ts", "soil_moisture", "soil_temp",
                   "pasture_height", "coverage", "air_temp", "humidity", "battery"],
        "units": {"soil_moisture": "%", "soil_temp": "℃", "pasture_height": "cm",
                  "coverage": "%", "air_temp": "℃", "humidity": "%", "battery": "%"},
        "token_required": bool(os.environ.get("PASTURE_SENSOR_TOKEN", "").strip()),
    })


@app.route("/api/pasture/sensor/upload", methods=["POST"])
def api_pasture_sensor_upload():
    """草场传感器直传：原始报文归档 -> 清洗 -> 入库。"""
    try:
        from src import pasture_monitor as PM
        from src import pasture_store as PS
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify({"ok": False, "error": "请求体需为 JSON 对象"}), 400
        expected = os.environ.get("PASTURE_SENSOR_TOKEN", "").strip()
        if expected:
            token = request.headers.get("X-Sensor-Token") or d.get("token")
            if token != expected:
                return jsonify({"ok": False, "error": "传感器令牌无效"}), 401
        folder = Path(C.DATA_DIR) / PASTURE_INCOMING_SUBDIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        device = str(d.get("device_id") or "SENSOR").strip()[:64] or "SENSOR"
        dest = folder / f"{stamp}_{secure_filename(device) or 'SENSOR'}.json"
        dest.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        saved = dest.relative_to(C.DATA_DIR).as_posix()

        prev = PS.latest_sensor(str(d.get("plot") or "").strip() or None)
        cleaned = PM.clean_record(d, prev)
        if not cleaned.get("ok"):
            return jsonify({"ok": False, "error": cleaned.get("error"),
                            "issues": cleaned.get("issues", []),
                            "saved_file": saved}), 400
        PS.add_sensor(cleaned["record"], cleaned["issues"], d)
        return jsonify({"ok": True, "record": cleaned["record"],
                        "issues": cleaned["issues"], "saved_file": saved,
                        "received_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pasture/sensor/latest")
def api_pasture_sensor_latest():
    """最新传感器数据与最近历史。"""
    try:
        from src import pasture_store as PS
        plot = (request.args.get("plot") or "").strip() or None
        limit = int(request.args.get("limit", 10))
        return jsonify({"ok": True, "latest": PS.latest_sensor(plot),
                        "items": PS.list_sensors(limit, plot)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pasture/detect")
def api_pasture_detect():
    """草场检测：气象实时数据 + 最新传感器数据融合评估。"""
    try:
        from src import pasture_monitor as PM
        from src import pasture_store as PS
        from src import weather as W
        plot = (request.args.get("plot") or "").strip() or None
        sensor = PS.latest_sensor(plot)
        try:
            weather = W.fetch_moji(force=request.args.get("refresh") == "1")
        except Exception:  # noqa: BLE001 气象失败仍可用传感器数据
            weather = None
        res = PM.detect(sensor, weather)
        res["issues"] = (sensor or {}).get("issues", [])
        res["sensor_history"] = PS.list_sensors(10, plot)
        res["data_sources"] = {
            "weather": (weather or {}).get("provider") if weather else "不可用",
            "sensor": (sensor or {}).get("device_id") if sensor else "暂无",
            "sensor_count": len(res["sensor_history"]),
        }
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pda/resource/upload", methods=["POST"])
def api_pda_resource_upload():
    try:
        from src import resource_import as RI
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify({"ok": False, "error": "请求体需为 JSON 对象"}), 400
        expected = os.environ.get("PDA_UPLOAD_TOKEN", "").strip()
        if expected:
            token = request.headers.get("X-PDA-Token") or d.get("token")
            if token != expected:
                return jsonify({"ok": False, "error": "PDA 令牌无效"}), 401
        kind = str(d.get("kind") or "weight").strip()
        if kind not in RI.KINDS:
            return jsonify({"ok": False, "error": "kind 需为 weight 或 pasture"}), 400
        device_id = str(d.get("device_id") or "PDA").strip()[:64] or "PDA"
        records = d.get("records") or d.get("data") or [d]
        if not isinstance(records, list):
            return jsonify({"ok": False, "error": "records 需为数组"}), 400
        folder = Path(C.DATA_DIR) / PDA_INCOMING_SUBDIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = folder / f"{stamp}_{secure_filename(device_id) or 'PDA'}_resource.json"
        dest.write_text(json.dumps({"kind": kind, "device_id": device_id,
                                    "records": records}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        res = RI.import_records(kind, [r for r in records if isinstance(r, dict)], source="pda")
        res.update({"device_id": device_id,
                    "saved_file": dest.relative_to(C.DATA_DIR).as_posix(),
                    "received_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/trace/overview", methods=["GET"])
def api_trace_overview():
    """群体五环节总览与完整性状态。"""
    try:
        from src import traceability as T
        limit = int(request.args.get("limit", 100))
        return jsonify(T.overview(limit))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/trace/events", methods=["POST"])
def api_trace_event():
    """追加出生/养殖/屠宰/销售/餐桌事件，不同步复制健康与草场指标。"""
    try:
        from src import traceability as T
        return jsonify(T.register(request.get_json(silent=True)))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/trace/qr/<key>.svg", methods=["GET"])
def api_trace_qr(key):
    """生成消费查询入口二维码（SVG，可直接打印到耳标或包装）。"""
    try:
        from io import BytesIO
        import qrcode
        import qrcode.image.svg
        target = url_for("trace_consumer", key=key, _external=True)
        qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,
                           box_size=10, border=2)
        qr.add_data(target)
        qr.make(fit=True)
        image = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
        output = BytesIO()
        image.save(output)
        resp = Response(output.getvalue(), mimetype="image/svg+xml")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp
    except ImportError:
        return jsonify({"ok": False, "error": "缺少 qrcode 依赖，请安装 requirements.txt"}), 503
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/trace/<key>", methods=["GET"])
def trace_consumer(key):
    """扫码后进入资源与经营的消费查询视图。"""
    return redirect(url_for("index", trace=key) + "#rTrace")


@app.route("/api/trace/<key>", methods=["GET"])
def api_trace(key):
    """统一溯源查询：个体号、耳标、溯源码或批次号。"""
    try:
        from src import traceability as T
        return jsonify(T.build(key))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


# ======================== API：羊只销售 ========================
@app.route("/api/sales/overview")
def api_sales_overview():
    """营销总览：本地销售台账 + 存栏 + 国家统计局市场基线。

    响应结果按 year 做 5 分钟内存缓存，避免每次都聚合。
    """
    try:
        from src import sales as S
        year = request.args.get("year") or str(time.localtime().tm_year)
        # 简易 TTL 缓存
        now = time.time()
        _cache = app.config.setdefault("_sales_overview_cache", {})
        cached = _cache.get(year)
        if cached and now - cached["t"] < 300:
            return jsonify(cached["v"])
        result = S.overview(year)
        _cache[year] = {"v": result, "t": now}
        # 只保留最近 3 年
        if len(_cache) > 5:
            for k in list(_cache)[:-5]:
                del _cache[k]
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return _err(str(e))


@app.route("/api/sales/records", methods=["GET", "POST"])
def api_sales_records():
    """销售台账：GET 查询，POST 新增一条销售记录。"""
    try:
        from src import sales as S
        if request.method == "POST":
            return jsonify(S.add(request.get_json(silent=True) or {}))
        return jsonify(S.records(
            year=request.args.get("year"), channel=request.args.get("channel"),
            region=request.args.get("region"), q=request.args.get("q"),
            limit=int(request.args.get("limit", 200))))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sales/records/<int:rid>", methods=["DELETE"])
def api_sales_record_delete(rid):
    """删除一条销售台账记录（溯源账本本身仍然只追加）。"""
    try:
        from src import sales as S
        res = S.delete(rid)
        return jsonify(res), (200 if res.get("ok") else 404)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sales/sync/trace", methods=["POST"])
def api_sales_sync_trace():
    """把全程溯源中的「销售」环节事件同步到销售台账（按事件幂等）。"""
    try:
        from src import sales as S
        return jsonify(S.sync_trace())
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sales/market")
def api_sales_market():
    """国家统计局羊只指标：frequency=annual|quarterly|monthly，可指定 indicator。"""
    try:
        from src import sales as S
        return jsonify(S.market(request.args.get("frequency") or "annual",
                                request.args.get("indicator")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sales/market/import", methods=["POST"])
def api_sales_market_import():
    """导入官网导出的月度/季度/年度/地区数据（CSV/Excel/JSON）。"""
    try:
        from src import prod_import as PI
        from src import sales as S
        f = request.files.get("file")
        if f and f.filename:
            raw = f.read()
            if not raw:
                return jsonify({"ok": False, "error": "文件为空"}), 400
            records, _ = PI.read_table(raw, f.filename)
            return jsonify(S.import_market(records))
        body = request.get_json(silent=True) or {}
        records = body.get("records") if isinstance(body, dict) else body
        if not isinstance(records, list):
            return jsonify({"ok": False, "error": "请上传文件或提供 records 数组"}), 400
        return jsonify(S.import_market(records))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500



# ======================== API：气象监测与告警中心 ========================
@app.route("/api/weather", methods=["GET"])
def api_weather():
    """读取实时气象（墨迹天气，每小时自动刷新一次）并评估风险。

    查询参数
    --------
    lat, lon : 牧场坐标（缺省为青海省祁连县）
    stage    : adult 成羊 / lamb 羔羊（影响冷应激阈值）
    refresh  : 1/true 时忽略 1 小时缓存，立即重新读取

    返回
    ----
    成功：{ok, source:"moji", now, daily, hourly, level, risks[], wind_chill_c, metrics}
    读取失败：{ok:false, configured, message/error}
    """
    try:
        from src import weather as W
        from src import weather_store as WS
        lat = float(request.args.get("lat", C.WEATHER_DEFAULT_LAT))
        lon = float(request.args.get("lon", C.WEATHER_DEFAULT_LON))
        stage = request.args.get("stage", C.WEATHER_DEFAULT_STAGE)
        refresh = request.args.get("refresh", "").lower() in ("1", "true", "yes")

        # 实时气象：默认墨迹天气；读取失败且配置了和风天气密钥时回退
        data = W.fetch_moji(force=refresh)
        if not data.get("ok"):
            fallback = W.fetch_weather(lat, lon)
            if fallback.get("ok"):
                data = fallback
            elif not fallback.get("configured"):
                return jsonify({"ok": False, "configured": False, "source": "moji",
                                "message": (data.get("error") or "墨迹天气读取失败")
                                           + "；可在下方手动录入气象进行评估。"}), 200
            else:
                return jsonify({"ok": False, "configured": True, "source": "moji",
                                "error": (data.get("error") or "墨迹天气读取失败")
                                         + "；" + (fallback.get("error") or "")}), 502

        res = W.assess_from_qweather(data, stage=stage)
        if res.get("ok"):
            # 留存实时气象快照，供与自建站交叉校验
            try:
                WS.save("moji" if data.get("source") == "moji" else "api",
                        data.get("now", {}))
            except Exception:  # noqa: BLE001 存储失败不影响主流程
                pass
            res.update({"provider": data.get("provider"),
                        "location": data.get("location"),
                        "now": data.get("now"), "daily": data.get("daily"),
                        "hourly": data.get("hourly"), "air": data.get("air")})
            return jsonify(res)
        code = 200 if res.get("configured") is False else 502
        return jsonify(res), code
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


def _start_weather_hourly_refresh():
    """后台线程：每小时从墨迹天气读取一次实时气象并留档。"""
    if getattr(_start_weather_hourly_refresh, "_started", False):
        return

    def loop():
        while True:
            try:
                from src import weather as W
                from src import weather_store as WS
                data = W.fetch_moji(force=True)
                if data.get("ok"):
                    WS.save("moji", data.get("now", {}))
            except Exception:  # noqa: BLE001 后台任务失败不中断服务
                pass
            time.sleep(3600)

    threading.Thread(target=loop, name="weather-hourly", daemon=True).start()
    _start_weather_hourly_refresh._started = True


@app.route("/api/weather/station", methods=["POST"])
def api_weather_station():
    """自建气象站数据上报（预留通道，与公开 API 互为印证）。

    请求体示例（字段别名兼容常见命名）
    ----------------------------------
    {"device_id":"QL-WS-01","obs_time":"2026-11-11 14:00",
     "temp":-6.2,"humidity":48,"pressure":742,"wind_speed":5.4,
     "wind_dir":"西北","precip":0,"uv_index":3,"aqi":45,"pm25":22}

    返回：{ok, source:"station", now, level, risks[], persisted?}
    """
    try:
        from src import weather as W
        from src import weather_store as WS
        from src import alert_center as AC
        d = request.get_json(force=True) or {}
        now = W.station_to_now(d)
        if not now:
            return jsonify({"ok": False, "error": "未识别到有效气象字段"}), 400
        WS.save("station", now, obs_time=d.get("obs_time"))
        res = W.assess_from_qweather(
            {"ok": True, "now": now, "daily": [], "hourly": [], "source": "station"},
            stage=str(d.get("stage") or C.WEATHER_DEFAULT_STAGE))
        res["now"] = now
        if d.get("persist"):
            res["persisted"] = AC.sync_weather_alerts(
                res, source="自建气象站", auto_resolve=bool(d.get("auto_resolve")))
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/weather/station/latest", methods=["GET"])
def api_weather_station_latest():
    """查询自建站最近一次上报。"""
    from src import weather_store as WS
    rec = WS.latest("station")
    return jsonify({"ok": True, "record": rec})


@app.route("/api/weather/reference", methods=["POST"])
def api_weather_reference():
    """录入墨迹天气 APP 参照读数（人工），用于校验另外两路数据。

    请求体：与自建站相同字段（temp/humidity/pressure/wind_speed/...）
    墨迹天气无公开 API，此接口是其数据进入校验闭环的唯一合规方式。
    """
    try:
        from src import weather as W
        from src import weather_store as WS
        d = request.get_json(force=True) or {}
        now = W.station_to_now(d)
        if not now:
            return jsonify({"ok": False, "error": "未识别到有效气象字段"}), 400
        WS.save("moji", now, obs_time=d.get("obs_time"))
        return jsonify({"ok": True, "source": "moji", "now": now})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/weather/compare", methods=["GET"])
def api_weather_compare():
    """交叉校验：实时气象（墨迹天气）↔ 自建气象站。

    以实时气象为基准，逐字段比对并返回一致率与结论。
    """
    try:
        from src import weather as W
        from src import weather_store as WS
        realtime_rec = WS.latest("moji") or WS.latest("api")
        station_rec = WS.latest("station")
        realtime_now = (realtime_rec or {}).get("payload") or None
        station_now = (station_rec or {}).get("payload") or None
        result = W.compare(realtime_now, station_now, "实时气象", "自建气象站")
        result.update({
            "ok": True,
            "api_recorded_at": (realtime_rec or {}).get("recorded_at"),
            "other_recorded_at": (station_rec or {}).get("recorded_at"),
            "api_now": realtime_now, "other_now": station_now,
        })
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/weather/fields", methods=["GET"])
def api_weather_fields():
    """返回统一字段口径（对齐墨迹天气展示项）与坐标信息。"""
    from src import weather as W
    return jsonify({"ok": True, "fields": W.FIELDS, "location": W.LOCATION,
                    "tolerance_note": "交叉校验以公开 API 为基准，超出 tol 判为偏差"})


@app.route("/api/weather/manual", methods=["POST"])
def api_weather_manual():
    """手动录入实测气象并评估风险（无 API 密钥时的可用路径）。

    请求体：{temp_c, wind_ms, precip_24h_mm, precip_12h_mm, precip_6h_mm,
             snow_depth_cm, humidity, text, temp_min_c, temp_drop_24h_c,
             temp_drop_48h_c, stage, persist, auto_resolve}
    persist=true 时同时写入告警中心；auto_resolve=true 时本轮未命中的
    气象告警自动关闭（预警解除）。
    """
    try:
        from src import weather as W
        from src import alert_center as AC
        d = request.get_json(force=True) or {}

        def num(k, default=None):
            v = d.get(k)
            try:
                return default if v in (None, "") else float(v)
            except (TypeError, ValueError):
                return default

        res = W.assess(
            temp_c=num("temp_c", 0.0), wind_ms=num("wind_ms", 0.0),
            precip_24h_mm=num("precip_24h_mm", 0.0), humidity=num("humidity"),
            text=str(d.get("text") or ""), temp_min_c=num("temp_min_c"),
            temp_drop_24h_c=num("temp_drop_24h_c"),
            stage=str(d.get("stage") or C.WEATHER_DEFAULT_STAGE),
            temp_drop_48h_c=num("temp_drop_48h_c"),
            precip_12h_mm=num("precip_12h_mm"),
            precip_6h_mm=num("precip_6h_mm"),
            snow_depth_cm=num("snow_depth_cm"))
        res["ok"] = True
        if d.get("persist"):
            res["persisted"] = AC.sync_weather_alerts(
                res, source="手动录入气象", auto_resolve=bool(d.get("auto_resolve")))
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/alerts", methods=["GET"])
def api_alerts():
    """查询告警列表与统计。

    查询参数：status=active|open|ack|resolved|all，level，signal，category，limit
    """
    try:
        from src import alert_center as AC
        items = AC.list_alerts(
            status=request.args.get("status", "active"),
            level=request.args.get("level", ""),
            category=request.args.get("category", ""),
            limit=int(request.args.get("limit", 100)),
            signal=request.args.get("signal", ""))
        return jsonify({"ok": True, "items": items, "stats": AC.stats(),
                        "signals": AC.SIGNAL_META})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e), "items": []}), 500


@app.route("/api/alerts/<int:alert_id>", methods=["GET"])
def api_alert_detail(alert_id):
    """单条告警详情（含产生/刷新/升级/确认/关闭/自动解除时间线）。"""
    try:
        from src import alert_center as AC
        item = AC.get_alert(alert_id)
        if not item:
            return jsonify({"ok": False, "error": "告警不存在"}), 404
        return jsonify({"ok": True, "item": item})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/alerts/scan", methods=["POST"])
def api_alerts_scan():
    """执行一次实时气象扫描并落库告警（可挂定时任务）。

    请求体可含 lat/lon/stage/auto_resolve（默认 true：风险解除自动关闭）。
    实时气象取自墨迹天气（每小时缓存），读取失败时回退公开 API。
    """
    try:
        from src import weather as W
        from src import alert_center as AC
        d = request.get_json(silent=True) or {}
        lat = float(d.get("lat", C.WEATHER_DEFAULT_LAT))
        lon = float(d.get("lon", C.WEATHER_DEFAULT_LON))
        stage = str(d.get("stage") or C.WEATHER_DEFAULT_STAGE)
        data = W.fetch_moji()
        if not data.get("ok"):
            data = W.fetch_weather(lat, lon)
        res = W.assess_from_qweather(data, stage=stage)
        if not res.get("ok"):
            return jsonify(res), (200 if res.get("configured") is False else 502)
        res["persisted"] = AC.sync_weather_alerts(
            res, auto_resolve=bool(d.get("auto_resolve", True)))
        return jsonify(res)
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/alerts/ack", methods=["POST"])
def api_alerts_ack():
    """确认告警。请求体：{id, by}"""
    try:
        from src import alert_center as AC
        d = request.get_json(force=True) or {}
        return jsonify(AC.ack_alert(int(d["id"]), str(d.get("by") or "值班员")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/alerts/resolve", methods=["POST"])
def api_alerts_resolve():
    """关闭告警。请求体：{id, note, by}"""
    try:
        from src import alert_center as AC
        d = request.get_json(force=True) or {}
        return jsonify(AC.resolve_alert(int(d["id"]), str(d.get("note") or ""),
                                        str(d.get("by") or "值班员")))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/alerts/rules", methods=["GET"])
def api_alerts_rules():
    """返回气象预警规则、四色信号定义与阈值依据（用于前端展示与现场校准）。"""
    from src import weather as W
    return jsonify({"ok": True, "rules": W.RULES, "signals": W.SIGNALS,
                    "levels": W.LEVEL_ORDER,
                    "note": "阈值依据《气象灾害预警信号发布与传播办法》、"
                            "绵羊 THI（Marai et al., 2007）与 NWS 家畜冷应激思路；"
                            "可按牧场海拔与羊群结构在 src/weather.py 的 RULES 中校准"})


# ======================== API：产奶分析 ========================
@app.route("/api/milk", methods=["POST"])
def api_milk():
    """产奶综合分析：标准乳折算 + 参考区间评分 + 泌乳曲线。

    请求体（JSON）
    --------------
    {
      "sheep_id":        "QL001",   # 羊只编号（可选）
      "milk_yield_kg":   1.2,       # 日产奶量(kg)（必填）
      "fat_rate_pct":    6.8,       # 乳脂率(%)（必填）
      "protein_rate_pct":5.2,       # 乳蛋白率(%)（必填）
      "lactose_pct":     4.8,       # 乳糖率(%)（可选）
      "scc_k":           320,       # 体细胞数(千个/mL)（可选）
      "parity":          2,         # 胎次（可选）
      "dim":             90,        # 泌乳天数（可选）
      "records": [{"dim":10,"milk_yield_kg":1.6}, ...]  # test-day 记录（可选）
    }

    返回（JSON）
    -----------
    保留旧字段 fcm / score / level / advice / milk_yield_kg / fat_rate_pct /
    protein_rate_pct，新增：
      fpcm         乳脂乳蛋白校正乳（绵羊奶国际口径）
      dimensions   各维度得分（产量/乳脂/乳蛋白/乳品质）
      warnings     数据质量告警
      reference    参考区间
      lactation    泌乳曲线拟合结果（提供 records 时返回）

    推理逻辑
    --------
    1) FPCM = M×(0.337+0.116·F%+0.060·P%)；FCM4 = 0.4M+15(F/100)M
    2) 区间评分：各性状落在文献最优带内满分，偏离后线性衰减
    3) 加权：产量40% / 乳脂20% / 乳蛋白25% / 乳品质15%（缺失维度自动归一化）
    4) 泌乳曲线：Wood / Wilmink 拟合，取残差小者，导出高峰日产、达峰天数、
       泌乳持续力与 305 天产奶量
    """
    data = request.get_json(force=True)
    try:
        from src.milk_analysis import MilkSample, analyze, analyze_lactation

        def _opt_f(key):
            v = data.get(key)
            try:
                return None if v in (None, "") else float(v)
            except (TypeError, ValueError):
                return None

        sample = MilkSample(
            sheep_id=str(data.get("sheep_id") or "未命名"),
            milk_yield_kg=float(data.get("milk_yield_kg", 0)),
            fat_rate_pct=float(data.get("fat_rate_pct", 0)),
            protein_rate_pct=float(data.get("protein_rate_pct", 0)),
            lactose_pct=_opt_f("lactose_pct"),
            scc_k=_opt_f("scc_k"),
            parity=int(data["parity"]) if data.get("parity") not in (None, "") else None,
            dim=int(data["dim"]) if data.get("dim") not in (None, "") else None,
        )
        report = analyze(sample)
        if data.get("records"):
            report["lactation"] = analyze_lactation(data["records"])
        return jsonify(report)
    except (TypeError, ValueError) as e:
        return jsonify({"error": f"参数错误：{e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：品种识别 ========================
_BREED_LOCK = threading.Lock()
_BREED_CACHE = {"key": None, "model": None, "name": None}


def _load_breed_model():
    """按 v3 → v2 → baseline 优先级加载品种模型，并按文件修改时间缓存。

    每个请求都 load_model 会带来数百毫秒开销；模型文件更新（重新训练）后
    mtime 变化自动重新加载，兼顾速度与热更新。

    TF 不可用时直接返回 (None, None)，由路由层返回降级提示。
    """
    if not _TF_AVAILABLE:
        return None, None
    for name in ("breed_cnn_v3.keras", "breed_cnn_v2.keras", "breed_cnn.keras"):
        path = C.MODEL_DIR / name
        if not path.exists():
            continue
        key = (str(path), path.stat().st_mtime)
        with _BREED_LOCK:
            if _BREED_CACHE["key"] != key:
                _BREED_CACHE["model"] = tf.keras.models.load_model(str(path))
                _BREED_CACHE["key"] = key
                _BREED_CACHE["name"] = name
            return _BREED_CACHE["model"], _BREED_CACHE["name"]
    return None, None


# ======================== API：育种分析（v6 表型+基因） ========================
_BREEDING_LOCK = threading.Lock()
_BREEDING_CACHE = {"key": None, "model": None, "meta": None, "v6": None, "v6_key": None}


def _load_breeding_meta():
    """读取育种元信息（优先 v6：10 项表型、参考区间、基因位点面板）。"""
    if _BREEDING_CACHE["meta"] is None:
        from src import phenotype as P
        try:
            _BREEDING_CACHE["meta"] = (P.load_meta("breeding_v6_meta.json")
                                       or P.load_meta("breeding_v5_meta.json")
                                       or P.load_meta())
        except Exception:
            _BREEDING_CACHE["meta"] = {}
    return _BREEDING_CACHE["meta"] or None


def _load_breeding_v6(path):
    """按文件修改时间缓存育种 v6 模型包（joblib），重新训练后自动热加载。"""
    key = (str(path), path.stat().st_mtime)
    with _BREEDING_LOCK:
        if _BREEDING_CACHE["v6_key"] != key:
            import joblib
            _BREEDING_CACHE["v6"] = joblib.load(path)
            _BREEDING_CACHE["v6_key"] = key
        return _BREEDING_CACHE["v6"]


def _load_breeding_v4_model(path):
    """按文件修改时间缓存育种 v4 模型，重新训练后自动热加载。"""
    if not _TF_AVAILABLE:
        return None
    key = (str(path), path.stat().st_mtime)
    with _BREEDING_LOCK:
        if _BREEDING_CACHE["key"] != key:
            _BREEDING_CACHE["model"] = tf.keras.models.load_model(str(path))
            _BREEDING_CACHE["key"] = key
        return _BREEDING_CACHE["model"]



def _breed_views(img, size):
    """构造与训练一致的 3 个 TTA 视图（原图 / 水平翻转 / 亮度 +5%）。"""
    import numpy as np
    x = np.asarray(img, dtype=np.float32)          # 0-255, (size, size, 3)
    views = [x, x[:, ::-1], np.clip(x * 1.05, 0, 255)]
    return [v[None, ...] for v in views]


@app.route("/api/breed", methods=["POST"])
def api_breed():
    """品种识别：上传羊只照片，返回品种预测（v3 迁移学习 + TTA）。

    请求体（multipart/form-data）
    -----------------------------
    "image": 图片文件（JPG/PNG，任意尺寸）

    返回（JSON）
    -----------
    {
      "breed":          预测品种名称,
      "confidence":     预测置信度(0-1),
      "all_probs":      {品种名: 概率, ...} 全类别概率分布,
      "top3":           [{breed, prob}, ...] 概率最高的3类,
      "low_confidence": 置信度是否低于0.6（需提示补拍）,
      "advice":         低置信时的拍摄建议,
      "model_version":  "v3" / "v2" / "baseline",
      "tta_views":       TTA 视图数
    }
    失败: {"error": "..."}, 400或500

    推理逻辑
    --------
    1. 读图 → 按 EXIF 校正方向 → 中心裁剪为正方形（避免拉伸变形）
       → 缩放到模型输入尺寸（v3 为 160×160）。
    2. 模型选择：breed_cnn_v3.keras（MobileNetV2迁移学习）
       > breed_cnn_v2.keras > breed_cnn.keras，加载后缓存。
    3. 输入尺度：v3/v2 输入原始 0-255；baseline 输入 0-1（与各自训练一致）。
    4. 3 视图 TTA（原图/翻转/提亮）平均概率 → 温度缩放 → argmax
       → Top3 + 置信度 + 低置信提示。
    """
    if not _TF_AVAILABLE:
        return jsonify({
            "error": "AI 品种识别功能在云端部署模式下暂不可用",
            "reason": "TensorFlow 在免费云平台内存不足，已降级关闭 AI 推理功能。",
            "hint": "如需完整 AI 功能，请在本地运行或使用自建服务器部署。"
        }), 503
    try:
        import numpy as np
        from PIL import Image, ImageOps

        f = request.files.get("image")
        if not f:
            return jsonify({"error": "未上传图片"}), 400

        model, model_name = _load_breed_model()
        if model is None:
            return jsonify({"error": "模型未训练，请先运行训练"}), 500

        # 模型期望输入尺寸（v3=160，v2/baseline=128）
        size = int(model.input_shape[1])

        img = Image.open(f)
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2,
                        (w + side) // 2, (h + side) // 2))
        img = img.resize((size, size), Image.BILINEAR)

        if model_name.startswith("breed_cnn_v3"):
            probs = np.zeros(model.output_shape[-1], dtype=np.float32)
            for v in _breed_views(img, size):
                probs += model.predict(v, verbose=0)[0]
            probs /= 3.0
            # 温度缩放（T=0.6）：校正小样本+标签平滑导致的过度保守概率
            probs = probs ** (1.0 / 0.6)
            probs = probs / probs.sum()
            version, views = "v3", 3
        else:
            arr = np.asarray(img, dtype=np.float32)[None, ...]
            if model_name == "breed_cnn.keras":       # baseline 训练输入为 0-1
                arr = arr / 255.0
            probs = model.predict(arr, verbose=0)[0]
            version, views = ("v2" if "v2" in model_name else "baseline"), 1

        order = np.argsort(probs)[::-1]
        idx = int(order[0])
        conf = float(probs[idx])
        top3 = [{"breed": C.BREED_CLASSES[i], "prob": round(float(probs[i]), 4)}
                for i in order[:3]]
        low = conf < 0.6

        result = {
            "breed": C.BREED_CLASSES[idx],
            "confidence": round(conf, 4),
            "all_probs": {C.BREED_CLASSES[i]: round(float(probs[i]), 4)
                          for i in range(len(C.BREED_CLASSES))},
            "top3": top3,
            "low_confidence": low,
            "advice": ("置信度偏低，建议在光照充足、羊只正面入镜、背景干净时补拍；"
                       "或补充该品种真实样本后重新训练。") if low else "",
            "model_version": version,
            "tta_views": views,
        }

        # 识别为白藏羊时，附真实档案卡体尺参考区间，供用户核对表型是否符合
        if C.BREED_CLASSES[idx] == "白藏羊":
            meta = _load_breeding_meta() or {}
            ref = meta.get("reference_ranges", {})
            if ref:
                result["phenotype_reference"] = {
                    "source": meta.get("source", ""),
                    "n_records": meta.get("n_records", 0),
                    "ranges": ref,
                }
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：行为分析 ========================
@app.route("/api/behavior", methods=["POST"])
def api_behavior():
    """行为分析：输入加速度序列，返回行为分类。

    请求体（JSON）
    --------------
    {
      "sequence": [[x,y,z], ...]  # 可选，(48, 3) 三轴加速度序列
    }
    若不提供 sequence，则随机生成一段演示序列。

    返回（JSON）
    -----------
    {
      "behavior":       预测行为名称,
      "confidence":     置信度(0-1),
      "all_probs":      {行为名: 概率, ...},
      "model_version":  "v2"或"baseline"
    }

    推理逻辑
    --------
    1. 输入处理：若前端提供了加速度序列(48,3)，直接使用；
       否则随机生成正态分布序列用于演示。
    2. 模型选择：优先 behavior_v2.keras（TCN+注意力池化），
       降级到 behavior.keras（基线ConvLSTM）。
    3. v2模型包含自定义层 AttentionPooling，需通过 custom_objects 注册。
    4. 加载模型 → predict → 行为概率分布 → argmax得预测行为。
    """
    if not _TF_AVAILABLE:
        return jsonify({
            "error": "AI 行为识别功能在云端部署模式下暂不可用",
            "reason": "TensorFlow 在免费云平台内存不足，已降级关闭 AI 推理功能。",
            "hint": "如需完整 AI 功能，请在本地运行或使用自建服务器部署。"
        }), 503
    try:
        import numpy as np
        data = request.get_json(force=True)

        # 输入处理：使用前端提供的加速度序列，或随机生成演示序列
        seq = data.get("sequence")
        if seq:
            arr = np.array(seq, dtype=np.float32)[None, ...]  # (1, 48, 3)
        else:
            # 随机生成一段演示序列（正态分布模拟加速度波动）
            arr = np.random.randn(1, C.SEQ_LEN, C.SEQ_FEATURES).astype(np.float32)

        # 模型选择：优先v2（TCN+注意力），降级到基线
        model_path = C.MODEL_DIR / "behavior_v2.keras"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "behavior.keras"
        if not model_path.exists():
            return jsonify({"error": "模型未训练，请先运行训练"}), 500

        # 加载模型（v2含自定义层AttentionPooling，需注册）
        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path),
                                           custom_objects={
                                               "AttentionPooling": __import__(
                                                   "src.advanced_models",
                                                   fromlist=["AttentionPooling"]
                                               ).AttentionPooling
                                           } if "v2" in str(model_path) else {})
        probs = model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        result = {
            "behavior": C.BEHAVIOR_CLASSES[idx],
            "confidence": round(float(probs[idx]), 4),
            "all_probs": {C.BEHAVIOR_CLASSES[i]: round(float(probs[i]), 4)
                          for i in range(len(C.BEHAVIOR_CLASSES))},
            "model_version": "v2" if "v2" in str(model_path) else "baseline",
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== 行为视觉分析：公共逻辑 ========================
# 行为分类说明（用于前端结果展示与健康提示）
BEHAVIOR_EXPLAIN = {
    "采食": {
        "definition": "羊只低头啃食牧草或草料，头部随采食动作小幅摆动。",
        "normal": "成年羊每日累计采食约 6–9 小时，放牧条件下多集中在清晨与傍晚。",
        "health": "采食时间明显缩短或长期离群少食，可能提示草料不足、群体竞争或口腔/消化疾病。",
        "advice": "保证优质牧草与矿物质供给，合理控制放牧密度，异常个体及时隔离检查。",
    },
    "反刍": {
        "definition": "羊只将瘤胃内容物返回口腔反复咀嚼，多发生在卧息或安静站立时。",
        "normal": "健康羊每日反刍约 6–8 小时，每个食团咀嚼 50–70 次，节律平稳。",
        "health": "反刍次数或时长骤降，是瘤胃酸中毒、前胃弛缓等消化疾病的早期信号。",
        "advice": "保持粗饲料比例与充足饮水，精粗比突变时逐步过渡，发现反刍减少及时测体温并请兽医检查。",
    },
    "站立": {
        "definition": "四肢直立支撑身体、位置基本不动，属于休息与观察状态。",
        "normal": "健康羊在采食、反刍与卧息之间自然切换，清醒时会有较多站立。",
        "health": "长时间僵直站立、不愿卧下或频繁换腿，可能提示蹄部疼痛、环境不适或发热。",
        "advice": "检查圈舍地面、垫料与通风，定期修蹄并观察步态是否对称。",
    },
    "卧息": {
        "definition": "羊只伏卧或侧卧、身体贴地，呼吸平稳，是主要的休息方式。",
        "normal": "健康羊每日卧息约 8–12 小时，卧姿舒展、起卧自如。",
        "health": "卧息时间过长且伴随食欲下降、起卧困难，需排查瘤胃积食、产后瘫痪或蹄病。",
        "advice": "保持圈舍干燥防潮，提供足够躺卧空间，发现起卧困难及时检查。",
    },
    "行走": {
        "definition": "羊只出现明显位移与连续步态变化，包括转场、巡走与追逐。",
        "normal": "正常活动量随放牧与饲喂安排波动，步态应左右对称、节奏均匀。",
        "health": "跛行、步幅缩短或掉队，常见于蹄叶炎、腐蹄病或外伤。",
        "advice": "定期检查蹄部与肢势，保持运动场平整，发现跛行及时修蹄并隔离治疗。",
    },
}


def _decode_vision_frame(raw_bytes):
    """将上传的图片字节解码并缩放到 224×224（TensorFlow 实现）。"""
    img = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, [224, 224], antialias=True)
    return tf.cast(img, tf.float32) / 255.0


def _vision_frame_profile(img):
    """提取单帧视觉特征：前景掩码、体态比例、前景占比、边缘密度。"""
    import numpy as np

    gray = tf.image.rgb_to_grayscale(img)[..., 0]
    # 以图像四周像素中值估计背景色，再按颜色距离提取前景（羊只）
    b = 14
    border = tf.concat([
        tf.reshape(img[:b], [-1, 3]), tf.reshape(img[-b:], [-1, 3]),
        tf.reshape(img[:, :b], [-1, 3]), tf.reshape(img[:, -b:], [-1, 3]),
    ], axis=0)
    bg_rgb = np.median(border.numpy().reshape(-1, 3), axis=0)
    dist = tf.norm(img - tf.constant(bg_rgb, dtype=tf.float32), axis=-1)
    mask = tf.cast(dist > 0.18, tf.float32)[tf.newaxis, ..., tf.newaxis]
    # 形态学去噪：先膨胀填补空洞，再平滑并二值化
    mask = tf.nn.max_pool2d(mask, ksize=[1, 5, 5, 1], strides=[1, 1, 1, 1], padding="SAME")
    mask = tf.nn.avg_pool2d(mask, ksize=[1, 5, 5, 1], strides=[1, 1, 1, 1], padding="SAME")
    mask = tf.cast(mask[0, ..., 0] > 0.4, tf.float32)

    m = mask.numpy()
    fg_ratio = float(m.mean())
    ys, xs = np.where(m > 0.5)
    if len(ys) > 0:
        bbox_h = (float(ys.max()) - float(ys.min()) + 1.0) / 224.0
        bbox_w = (float(xs.max()) - float(xs.min()) + 1.0) / 224.0
        centroid_y = float(ys.mean()) / 224.0
    else:
        bbox_h = bbox_w = 0.0
        centroid_y = 0.5
    aspect = bbox_h / bbox_w if bbox_w > 0.02 else 0.0

    edges = tf.image.sobel_edges(gray[tf.newaxis, ..., tf.newaxis])
    edge_density = float(tf.reduce_mean(tf.abs(edges)).numpy())
    return {
        "gray": gray, "fg_ratio": fg_ratio, "aspect": aspect,
        "bbox_h": bbox_h, "bbox_w": bbox_w, "centroid_y": centroid_y,
        "edge": edge_density,
    }


def _vision_motion(prev_gray, cur_gray):
    """相邻采样帧的像素变化比例（0–1），作为运动强度。"""
    diff = tf.abs(prev_gray - cur_gray)
    return float(tf.reduce_mean(tf.cast(diff > 0.06, tf.float32)).numpy())


def _vision_behavior_probs(motion, aspect):
    """按运动强度 + 体态比例计算 5 类行为的概率分布。"""
    import numpy as np

    standing = max(0.0, min(1.0, (aspect - 0.45) / 0.45)) if aspect > 0 else 0.5
    lying = 1.0 - standing
    m = max(0.0, min(1.0, motion / 0.15))
    # 各行为对运动强度的偏好呈高斯分布，再叠加体态先验
    raw = {
        "采食": float(np.exp(-((m - 0.45) / 0.22) ** 2)) * (0.6 + 0.4 * standing),
        "反刍": float(np.exp(-((m - 0.18) / 0.16) ** 2)) * (0.5 + 0.5 * lying),
        "站立": float(np.exp(-((m - 0.04) / 0.12) ** 2)) * (0.4 + 0.6 * standing),
        "卧息": float(np.exp(-((m - 0.02) / 0.10) ** 2)) * (0.4 + 0.6 * lying),
        "行走": float(np.exp(-((m - 0.90) / 0.28) ** 2)),
    }
    names = list(C.BEHAVIOR_CLASSES)
    scores = np.array([raw[n] for n in names], dtype=np.float32)
    probs = tf.nn.softmax(scores * 3.0).numpy()
    return {names[i]: float(probs[i]) for i in range(len(names))}, standing


@app.route("/api/behavior/vision", methods=["POST"])
def api_behavior_vision():
    """视觉行为分析：支持单张图片或前端抽取的多帧视频画面。

    请求（multipart/form-data）
    --------------------------
    image  图片文件（单张）       —— 图片模式
    frames 多张图片文件（有序）   —— 视频模式（前端按时间抽取帧）
    times  可选，JSON 数组，每帧对应时间（秒）

    返回（JSON）
    -----------
    behavior/confidence/all_probs/timeline/explanation/features/note
    """
    if not _TF_AVAILABLE:
        return jsonify({
            "error": "AI 视觉行为分析功能在云端部署模式下暂不可用",
            "reason": "TensorFlow 在免费云平台内存不足，已降级关闭 AI 推理功能。",
            "hint": "如需完整 AI 功能，请在本地运行或使用自建服务器部署。"
        }), 503
    try:
        import numpy as np

        files = request.files.getlist("frames")
        single = request.files.get("image")
        if single is not None and single.filename:
            files = [single]
        files = [f for f in files if f and f.filename]
        if not files:
            return jsonify({"error": "请上传图片或视频帧"}), 400
        files = files[:12]

        mode = "video" if len(files) > 1 else "image"
        times = []
        raw_times = request.form.get("times")
        if raw_times:
            try:
                times = [float(t) for t in json.loads(raw_times)]
            except Exception:
                times = []

        profiles = []
        for f in files:
            profiles.append(_vision_frame_profile(_decode_vision_frame(f.read())))

        # 逐帧运动强度：首帧借用与第二帧的差异，便于视频时间线连续
        motions = []
        for i in range(len(profiles)):
            if len(profiles) == 1:
                motions.append(0.0)
            elif i == 0:
                motions.append(_vision_motion(profiles[0]["gray"], profiles[1]["gray"]))
            else:
                motions.append(_vision_motion(profiles[i - 1]["gray"], profiles[i]["gray"]))

        frame_probs, timeline = [], []
        for i, prof in enumerate(profiles):
            probs, standing = _vision_behavior_probs(motions[i], prof["aspect"])
            frame_probs.append(probs)
            name = max(probs, key=probs.get)
            timeline.append({
                "index": i,
                "time_s": round(times[i], 2) if i < len(times) else round(i * 0.5, 2),
                "behavior": name,
                "confidence": round(probs[name], 4),
                "posture": "站立" if standing >= 0.5 else "卧姿",
            })

        names = list(C.BEHAVIOR_CLASSES)
        avg = {n: float(np.mean([p[n] for p in frame_probs])) for n in names}
        behavior = max(avg, key=avg.get)
        confidence = avg[behavior]

        valid_aspect = [p["aspect"] for p in profiles if p["fg_ratio"] > 0.03]
        features = {
            "motion_avg": round(float(np.mean(motions)), 4),
            "aspect_avg": round(float(np.mean(valid_aspect)) if valid_aspect else 0.5, 3),
            "fg_ratio_avg": round(float(np.mean([p["fg_ratio"] for p in profiles])), 3),
            "edge_avg": round(float(np.mean([p["edge"] for p in profiles])), 4),
        }
        if mode == "image":
            note = "单张图片只包含体态信息，采食、反刍、行走的判断需要连续视频；结果仅作辅助参考。"
        else:
            note = f"共分析 {len(files)} 帧视频画面，时间跨度约 {timeline[-1]['time_s']} 秒；建议固定机位、羊只占画面 1/3 以上。"

        return jsonify({
            "mode": mode,
            "behavior": behavior,
            "confidence": round(float(confidence), 4),
            "all_probs": {n: round(avg[n], 4) for n in names},
            "frames_analyzed": len(files),
            "timeline": timeline,
            "explanation": BEHAVIOR_EXPLAIN[behavior],
            "features": features,
            "note": note,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：育种分析 ========================
@app.route("/api/breeding", methods=["GET", "POST"])
def api_breeding():
    """育种分析 v6：10 项真实表型 + 候选基因标记辅助。

    GET  —— 返回可录入的基因位点面板、文献依据、参考区间与权重；
    POST —— 提交表型（必填项按实际填写）与可选基因型，返回：
            phenotype_index（表型选择指数）
            genomic（基因型评分明细，未录入时为 None）
            breeding_index（表型 + 基因综合指数）
            grade / population_percentile / phenotype_fit / advice

    POST 请求体示例
    ---------------
    {
      "sheep_id": "QL-001",
      "phenotypes": {"毛辫长": 21, "体重": 38.7, "体高": 66,
                     "体斜长": 66, "胸围": 89, "腹围": 88,
                     "胸深": 38, "胸宽": 19, "管围": 7.4, "尻宽": 19},
      "age": 4,
      "genotypes": {"KAP3.2": "AA", "KAP7": "BB", "GDF9": "AB"}
    }

    说明：基因型由实验室检测报告录入；未录入时不作任何基因调整。
    """
    if request.method == "GET":
        meta = _load_breeding_meta() or {}
        from src import genetics as G
        return jsonify({
            "features": meta.get("features", []),
            "feature_labels": meta.get("feature_labels", []),
            "reference_ranges": meta.get("reference_ranges", {}),
            "index_weights": meta.get("index_weights", {}),
            "genetic_panel": meta.get("genetic_panel", G.panel()),
            "genetic_categories": meta.get("genetic_categories", G.CATEGORY_WEIGHTS),
            "genetic_adjustment_weight": meta.get("genetic_adjustment_weight", G.GENOMIC_WEIGHT),
            "genetic_sources": meta.get("genetic_sources", G.literature()),
            "metrics": meta.get("metrics", {}),
            "notice": "基因型需实验室检测录入；本评分为标记辅助选择排序，非 BLUP/GEBV。",
        })

    if not _TF_AVAILABLE:
        return jsonify({
            "error": "AI 育种评估功能在云端部署模式下暂不可用",
            "reason": "TensorFlow 在免费云平台内存不足，已降级关闭 AI 推理功能。",
            "hint": "如需完整 AI 功能，请在本地运行或使用自建服务器部署。"
        }), 503
    try:
        import numpy as np
        data = request.get_json(force=True)

        # ---------- v6：10 项表型 + 基因型标记辅助（优先） ----------
        v6_path = C.MODEL_DIR / "breeding_v6.pkl"
        v6_meta = _load_breeding_meta()
        if v6_path.exists() and v6_meta:
            bundle = _load_breeding_v6(v6_path)
            from src import genetics as G
            kp = data.get("keypoints", {}) or {}
            ph = data.get("phenotypes", {}) or {}
            kp_map = {"体重(kg)": "体重", "毛辫长(cm)": "毛辫长",
                      "体高(cm)": "体高", "体斜长(cm)": "体斜长",
                      "胸围(cm)": "胸围", "腹围(cm)": "腹围",
                      "胸深(cm)": "胸深", "胸宽(cm)": "胸宽",
                      "管围(cm)": "管围", "尻宽(cm)": "尻宽"}
            feats_all = bundle["features"]
            compact = bundle["compact_features"]
            ref = v6_meta.get("reference_ranges", {})
            labels = dict(zip(feats_all, v6_meta.get("feature_labels", feats_all)))

            def _raw_of(feat):
                keys = [kp_map[feat]]
                if feat == "体重(kg)":
                    keys.append("weight_kg")   # 兼容旧版前端字段
                for key in keys:
                    v = data.get(key)
                    if v is None and ph:
                        v = ph.get(key)
                    if v is None:
                        v = kp.get(key)
                    if v is not None and str(v).strip() != "":
                        return float(v)
                return None

            provided = {f: _raw_of(f) for f in feats_all}
            compact_ok = all(provided[f] is not None for f in compact)
            full_ok = all(v is not None for v in provided.values())

            # 区间校验只针对用户实际提供的项
            outliers = []
            for f, v in provided.items():
                if v is None:
                    continue
                lab = labels[f]
                lo, hi = ref.get(lab, {}).get("p10"), ref.get(lab, {}).get("p90")
                if lo is not None and hi is not None and not (lo <= v <= hi):
                    outliers.append(lab)

            if full_ok:
                row = [provided[f] for f in feats_all]
                phenotype_index = float(bundle["full"].predict([row])[0])
                route = "full"
            elif compact_ok:
                comp_vec = [provided[f] for f in compact]
                if sum(v is not None for v in provided.values()) > len(compact):
                    # 6~9 项：保留已提供的真实值，缺失项 Ridge 插补后走 full
                    row = []
                    for f in feats_all:
                        v = provided[f]
                        if v is None:
                            v = float(bundle["imputers"][f].predict([comp_vec])[0])
                        row.append(v)
                    phenotype_index = float(bundle["full"].predict([row])[0])
                    route = "imputed"
                else:
                    phenotype_index = float(bundle["compact"].predict([comp_vec])[0])
                    route = "compact"
            else:
                # 核心项也缺：用群体 P50 补齐后走 compact
                comp_vec = [provided[f] if provided[f] is not None
                            else ref.get(labels[f], {}).get("p50", 0) for f in compact]
                phenotype_index = float(bundle["compact"].predict([comp_vec])[0])
                route = "compact"

            phenotype_index = round(max(50.0, min(150.0, phenotype_index)), 2)

            # ---------- 基因型评分（标记辅助） ----------
            geno = G.score(data.get("genotypes", {}) or {})
            combined = round(max(50.0, min(150.0, phenotype_index + geno["adjustment"])), 2)

            # 群体百分位（用真实群体 P10/P50/P90 分段线性插值）
            ip = v6_meta.get("index_percentiles", {})
            pts = sorted([(ip.get("p10", 84.55), 10.0), (ip.get("p50", 100.98), 50.0),
                          (ip.get("p90", 114.23), 90.0)])
            if combined <= pts[0][0]:
                pct = max(1.0, 10.0 * combined / pts[0][0])
            elif combined >= pts[-1][0]:
                pct = min(99.9, 90.0 + 9.9 * (combined - pts[-1][0]) / max(pts[-1][0], 1e-8))
            else:
                pct = 50.0
                for (x0, p0), (x1, p1) in zip(pts, pts[1:]):
                    if x0 <= combined <= x1:
                        pct = p0 + (p1 - p0) * (combined - x0) / (x1 - x0 + 1e-8)
                        break
            pct = round(pct, 1)

            th = v6_meta.get("index_thresholds", {})
            grade = ("特级" if combined >= th.get("特级", 113)
                     else "一级" if combined >= th.get("一级", 103)
                     else "二级" if combined >= th.get("二级", 93) else "三级")
            n_provided = sum(v is not None for v in provided.values())
            advice_map = {
                "特级": "群体内排名前15%，建议作为核心种羊优先选配，扩大后代留种比例。",
                "一级": "群体内排名前40%，可用于繁殖群，配种时注意与优秀公羊选配。",
                "二级": "群体中上水平，建议保留观察后代表现，逐步提升体尺。",
                "三级": "体尺综合偏低，建议用于商品群生产，不作为核心留种。",
            }
            advice = advice_map[grade]
            if outliers:
                advice += f" 表型校验：{'、'.join(outliers)} 超出白藏羊群体 P10–P90 参考区间，请复核测量。"
            if geno.get("warnings"):
                advice += " 基因提示：" + "；".join(geno["warnings"])

            m = v6_meta.get("metrics", {}).get(route, {})
            route_desc = {"full": "完整10项表型", "imputed": "部分表型+Ridge插补",
                          "compact": "5项核心表型直训"}[route]
            return jsonify({
                "sheep_id": data.get("sheep_id", "未命名"),
                "breeding_index": combined, "phenotype_index": phenotype_index,
                "genomic": geno, "grade": grade, "advice": advice,
                "population_percentile": pct,
                "phenotype_fit": {"matched": n_provided - len(outliers),
                                  "total": n_provided, "outliers": outliers},
                "reference_ranges": ref,
                "index_weights": v6_meta.get("index_weights", {}),
                "model_version": "v6_phenotype_genotype",
                "inference_route": route,
                "model_version_desc": (
                    f"白藏羊10项档案卡表型（{v6_meta.get('n_records', 151)}只成年母羊）"
                    f"三层级Ridge·{route_desc}，R²={m.get('r2', '-')}；"
                    f"基因标记辅助（{len(geno.get('details', []))} 个位点）"
                ),
            })

        # ---------- v4：白藏羊真实档案卡表型模型（兼容回退） ----------
        v4_model_path = C.MODEL_DIR / "breeding_v4_real.keras"
        from src import phenotype as _P
        v4_meta = _P.load_meta("breeding_v4_real_meta.json")
        if v4_model_path.exists() and v4_meta:
            kp = data.get("keypoints", {}) or {}
            kp_map = {"体重(kg)": "weight_kg", "年龄": "age",
                      "体高(cm)": "体高", "体斜长(cm)": "体斜长",
                      "胸围(cm)": "胸围", "腹围(cm)": "腹围",
                      "胸深(cm)": "胸深", "胸宽(cm)": "胸宽",
                      "管围(cm)": "管围", "尻宽(cm)": "尻宽"}
            ref = v4_meta.get("reference_ranges", {})
            feats, outliers = [], []
            for feat, label in zip(v4_meta["features"], v4_meta["feature_labels"]):
                raw = data.get(kp_map[feat]) if feat in ("体重(kg)", "年龄") else kp.get(kp_map[feat])
                if raw is None or str(raw).strip() == "":
                    raw = ref.get(label, {}).get("p50", 0)
                val = float(raw)
                feats.append(val)
                lo = ref.get(label, {}).get("p10")
                hi = ref.get(label, {}).get("p90")
                if lo is not None and hi is not None and not (lo <= val <= hi):
                    outliers.append(label)

            arr = np.array([feats], dtype=np.float32)
            x_mean = np.array(v4_meta["x_mean"], dtype=np.float32)
            x_std = np.array(v4_meta["x_std"], dtype=np.float32)
            arr = (arr - x_mean) / x_std

            import tensorflow as tf
            model = _load_breeding_v4_model(v4_model_path)
            raw = float(model.predict(arr, verbose=0)[0, 0])
            index_val = round(raw * v4_meta["y_std"] + v4_meta["y_mean"], 2)
            index_val = max(50.0, min(150.0, index_val))

            # 群体百分位（正态近似）
            import math
            z = (index_val - v4_meta["y_mean"]) / (v4_meta["y_std"] + 1e-8)
            pct = round(100 * 0.5 * (1 + math.erf(z / math.sqrt(2))), 1)

            th = v4_meta.get("index_thresholds", {})
            grade = ("特级" if index_val >= th.get("特级", 113)
                     else "一级" if index_val >= th.get("一级", 103)
                     else "二级" if index_val >= th.get("二级", 93) else "三级")
            fit_n = len(feats) - len(outliers)
            advice_map = {
                "特级": "群体内排名前15%，建议作为核心种羊优先选配，扩大后代留种比例。",
                "一级": "群体内排名前40%，可用于繁殖群，配种时注意与优秀公羊选配。",
                "二级": "群体中上水平，建议保留观察后代表现，逐步提升体尺。",
                "三级": "体尺综合偏低，建议用于商品群生产，不作为核心留种。",
            }
            advice = advice_map[grade]
            if outliers:
                advice += f" 体尺校验：{'、'.join(outliers)} 超出白藏羊群体 P10–P90 参考区间，请复核测量。"

            return jsonify({
                "sheep_id": data.get("sheep_id", "未命名"),
                "breeding_index": index_val, "grade": grade, "advice": advice,
                "population_percentile": pct,
                "phenotype_fit": {"matched": fit_n, "total": len(feats), "outliers": outliers},
                "reference_ranges": ref,
                "model_version": "v4_real",
                "model_version_desc": (
                    f"白藏羊真实档案卡（{v4_meta.get('n_records', 151)}只成年母羊）MLP，"
                    f"R²={v4_meta.get('metrics', {}).get('r2', '-')}"
                ),
            })

        # ---------- 旧版：合成/扩充数据模型（保持兼容） ----------
        daily_gain = float(data.get("daily_gain_g", 200))
        keypoint_vals = data.get("keypoints", {})

        # 构建11维特征向量：[日增重, 体高, 体长, 胸深, 胸围, ...]
        feats = [daily_gain]
        for name in C.KEYPOINT_NAMES:
            feats.append(float(keypoint_vals.get(name, 70)))  # 缺失默认70cm
        arr = np.array([feats], dtype=np.float32)  # (1, 11)

        # 模型选择：优先v2扩充数据ResNet-MLP，其次扩充数据ResNet-MLP，再次点云体尺模型，最后基线
        model_path = C.MODEL_DIR / "breeding_v2_resnet.keras"
        model_version = "v2_resnet"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "breeding_expanded_resnet.keras"
            model_version = "expanded_resnet"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "breeding_expanded_mlp.keras"
            model_version = "expanded_mlp"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "breeding_pointcloud.keras"
            model_version = "pointcloud"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "breeding_v2.keras"
            model_version = "v2"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "breeding.keras"
            model_version = "baseline"
        if not model_path.exists():
            return jsonify({"error": "模型未训练，请先运行训练"}), 500

        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path))

        # 输入标准化：训练时X做了standardize，scaler参数已持久化（export_breeding_scaler.py）
        scaler_path = C.MODEL_DIR / "breeding_v2_scaler.json"
        y_mean, y_std = None, None
        if model_version in ("v2_resnet",) and scaler_path.exists():
            with open(scaler_path, "r", encoding="utf-8") as f:
                sc = json.load(f)
            x_mean = np.array(sc["x_mean"], dtype=np.float32)
            x_std = np.array(sc["x_std"], dtype=np.float32)
            arr = (arr - x_mean) / x_std
            y_mean, y_std = float(sc["y_mean"]), float(sc["y_std"])

        raw = float(model.predict(arr, verbose=0)[0, 0])  # 标准化输出值

        # 反标准化：目标y训练时做了标准化，须用训练集统计量精确还原 idx = raw*y_std + y_mean
        # 训练集育种指数分布：均值100.15、标准差7.83、范围约76~131
        if y_mean is None:
            y_mean, y_std = 100.15, 7.83  # 无scaler时的兜底（v2训练集统计量）
        index_val = round(raw * y_std + y_mean, 2)
        index_val = max(50.0, min(150.0, index_val))  # 防止分布外输入外推

        # 等级评定：阈值按训练集育种指数分布的分位数设定（约P90/P55/P22）
        grade = ("特级" if index_val > 110 else "一级" if index_val > 102
                 else "二级" if index_val > 94 else "三级")
        advice = ("该种羊综合育种指数优秀，建议作为核心种公羊使用。" if index_val > 110
                  else "育种指数良好，可用于繁殖群。" if index_val > 102
                  else "育种指数一般，建议观察后代表现再决定。" if index_val > 94
                  else "育种指数偏低，建议淘汰或仅作商品羊使用。")

        # 模型版本说明
        version_desc = {
            "v2_resnet": "1270只羊扩充数据ResNet-MLP模型（R²=0.88）",
            "expanded_resnet": "435只羊扩充数据ResNet-MLP模型（R²=0.89）",
            "expanded_mlp": "435只羊扩充数据MLP模型（R²=0.89）",
            "pointcloud": "点云体尺模型（基于三视角重建的82只真实体尺训练）",
            "v2": "残差MLP模型",
            "baseline": "基线模型"
        }

        return jsonify({
            "sheep_id": data.get("sheep_id", "未命名"),
            "breeding_index": index_val, "grade": grade, "advice": advice,
            "daily_gain_g": daily_gain,
            "model_version": model_version,
            "model_version_desc": version_desc.get(model_version, model_version),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：真实数据采集 ========================
# 实测数据落盘目录与主表（区别于模拟扩充数据，source 固定为"实测"）
REAL_COLLECT_DIR = C.RAW_DIR / "real_collect"
REAL_COLLECT_DIR.mkdir(parents=True, exist_ok=True)
REAL_MASTER_CSV = REAL_COLLECT_DIR / "real_breeding_records.csv"

# 采集字段（与上传的《白藏羊表型数据.xlsx》一致）
# 档案信息：文本类；体尺测量：数值类（cm/kg）
ARCHIVE_COLS = ["牧场名", "地址", "个体号", "免疫耳号", "品种", "出生地",
                "年度", "性别", "年龄", "被毛颜色"]
MEASURE_COLS = ["毛辫长(cm)", "体重(kg)", "体高(cm)", "体斜长(cm)", "胸围(cm)",
                "腹围(cm)", "胸深(cm)", "胸宽(cm)", "管围(cm)", "尻宽(cm)"]
# 体尺合理范围（基于白藏羊表型数据观测范围外放，单位与字段名一致）
REAL_RANGES = {
    "毛辫长(cm)": (5, 50), "体重(kg)": (15, 120),
    "体高(cm)": (40, 100), "体斜长(cm)": (40, 110),
    "胸围(cm)": (50, 140), "腹围(cm)": (50, 140),
    "胸深(cm)": (15, 60), "胸宽(cm)": (8, 40),
    "管围(cm)": (4, 14), "尻宽(cm)": (8, 35),
    "breeding_index": (50, 150),  # 可空
}
REAL_COLS = ARCHIVE_COLS + MEASURE_COLS + \
    ["breeding_index", "collect_date", "collector", "note", "source"]
# 个体号字段在系统中作为羊只唯一编号使用
SHEEP_ID_COL = "个体号"

# 生产链档案字段 ←→ 数据采集字段（ARCHIVE_COLS）映射：中文口径统一落到同一套库字段
PROD_ANIMAL_FIELDS = {
    "牧场名": "farm", "地址": "address", "个体号": "animal_id", "免疫耳号": "ear_tag",
    "品种": "breed", "出生地": "birth_place", "年度": "year", "性别": "sex",
    "年龄": "age", "被毛颜色": "coat_color",
    "出生日期": "birth_date", "来源": "origin", "胎次": "parity", "状态": "status",
}
# 体尺字段 ←→ observations 列名（权重/单位与 MEASURE_COLS 一致）
PROD_MEASURE_FIELDS = {
    "毛辫长": "wool_length", "体重": "weight", "体高": "body_height",
    "体斜长": "body_slant", "胸围": "chest_girth", "腹围": "abdomen_girth",
    "胸深": "chest_depth", "胸宽": "chest_width", "管围": "cannon_girth",
    "尻宽": "rump_width",
}
# 体尺合理范围：直接复用采集校验的 REAL_RANGES（去掉单位后缀后按字段名索引）
PROD_MEASURE_RANGES = {re.sub(r"\(.*?\)", "", k): v for k, v in REAL_RANGES.items()
                       if k != "breeding_index"}


def _load_real_master():
    import pandas as pd
    if REAL_MASTER_CSV.exists():
        return pd.read_csv(REAL_MASTER_CSV, encoding="utf-8-sig")
    return pd.DataFrame(columns=REAL_COLS)


def _validate_real_row(rec, existing_ids):
    """校验单条实测记录，返回错误信息列表（空列表=通过）。"""
    errs = []
    sid = str(rec.get(SHEEP_ID_COL, "")).strip()
    if not sid:
        errs.append("个体号 为空")
    elif sid in existing_ids:
        errs.append(f"个体号 {sid} 已存在")

    # 档案必填项：牧场名、个体号、品种、性别
    for c in ["牧场名", "品种", "性别"]:
        if not str(rec.get(c, "")).strip():
            errs.append(f"{c} 为空")

    # 体尺数值校验
    for col, (lo, hi) in REAL_RANGES.items():
        v = rec.get(col)
        if col == "breeding_index" and (v is None or str(v).strip() in ("", "nan", "NaN")):
            continue  # 育种指数允许空缺（待评定的羊只）
        try:
            fv = float(v)
        except (TypeError, ValueError):
            errs.append(f"{col} 缺失或非数值")
            continue
        if not (lo <= fv <= hi):
            errs.append(f"{col}={fv} 超出合理范围[{lo},{hi}]")
    return errs


def _save_single_record(rec):
    """将单条记录另存为 {日期}_{个体号}.json，落盘到 data/real_collect/。

    与汇总 CSV 并存：汇总表用于列表/统计，单条 JSON 便于按羊只检索与核对。
    """
    import json
    sid = str(rec.get(SHEEP_ID_COL, "")).strip() or "unknown"
    date = str(rec.get("collect_date") or time.strftime("%Y-%m-%d")).strip()
    # 文件名只保留安全字符
    safe_sid = re.sub(r'[\\/:*?"<>|\s]+', "_", sid)
    fname = f"{date}_{safe_sid}.json"
    fp = REAL_COLLECT_DIR / fname
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return str(fp)


def _build_collect_template_csv():
    """构造采集模板 CSV 文本（UTF-8 BOM + 表头 + 示例行）。

    表头与《白藏羊表型数据.xlsx》一致：10 项档案 + 10 项体尺 + 育种指数/日期/采集人/备注。
    """
    import csv
    import io

    header = ARCHIVE_COLS + MEASURE_COLS + \
        ["breeding_index", "collect_date", "collector", "note"]
    # 示例行（参考白藏羊表型数据）
    rows = [
        ["觉太日家庭牧场", "峨堡镇", "001", "9422", "白藏羊", "峨堡镇峨堡村", "2024", "母", "3", "白",
         "19", "37.2", "66", "64", "87", "87", "35", "19", "7.2", "19",
         "", "2026-11-09", "张三", "示例行①：已评定可填育种指数，导入前删除"],
        ["觉太日家庭牧场", "峨堡镇", "002", "5421", "白藏羊", "峨堡镇峨堡村", "2024", "母", "3", "白",
         "21", "37.5", "65", "65", "89", "86", "38", "18", "7.4", "19",
         "", "2026-11-09", "张三", "示例行②：育种指数可留空"],
    ]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")  # CRLF：兼容 Excel/记事本
    writer.writerow(header)
    writer.writerows(rows)
    return "\ufeff" + buf.getvalue()  # BOM


@app.route("/api/collect/template")
def api_collect_template():
    """下载采集 CSV 模板（表头 + 示例行，与白藏羊表型数据字段一致）。"""
    text = _build_collect_template_csv()
    return Response(text, mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=baizang_collect_template.csv"})


@app.route("/api/collect/submit", methods=["POST"])
def api_collect_submit():
    """单条实测记录提交。档案+10项体尺；育种指数可空。

    每条记录同时写入：
      - 汇总 CSV（data/raw/real_collect/real_breeding_records.csv）供列表统计
      - 单条 JSON（{采集日期}_{个体号}.json）便于按羊只检索
    """
    import pandas as pd
    try:
        data = request.get_json(force=True)
        df = _load_real_master()
        existing_ids = set(df[SHEEP_ID_COL].astype(str)) if SHEEP_ID_COL in df.columns else set()
        errs = _validate_real_row(data, existing_ids)
        if errs:
            return jsonify({"ok": False, "errors": errs}), 400

        row = {c: data.get(c, "") for c in REAL_COLS}
        row["source"] = "实测"
        if not row.get("collect_date"):
            row["collect_date"] = time.strftime("%Y-%m-%d")
        # 体尺字段统一转浮点（空字符串保持空）
        for c in MEASURE_COLS:
            v = row.get(c)
            if v != "" and v is not None:
                try:
                    row[c] = float(v)
                except (TypeError, ValueError):
                    pass
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(REAL_MASTER_CSV, index=False, encoding="utf-8-sig")
        single_path = _save_single_record(row)
        return jsonify({"ok": True, "total": len(df),
                        "file": str(REAL_MASTER_CSV),
                        "single_file": single_path})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/collect/import", methods=["POST"])
def api_collect_import():
    """CSV 批量导入。请求体 JSON：{"content": "<csv文本>"}。
    逐行校验，返回接受/拒绝明细；仅接受行写入主表与单条 JSON。"""
    import io
    import pandas as pd
    try:
        data = request.get_json(force=True)
        content = data.get("content", "")
        if not content.strip():
            return jsonify({"error": "CSV 内容为空"}), 400
        src = pd.read_csv(io.StringIO(content), encoding="utf-8-sig")

        df = _load_real_master()
        existing_ids = set(df[SHEEP_ID_COL].astype(str)) if SHEEP_ID_COL in df.columns else set()
        accepted, rejected = [], []
        for i, rec in src.iterrows():
            r = rec.to_dict()
            errs = _validate_real_row(r, existing_ids)
            if errs:
                rejected.append({"row": int(i) + 2, "sheep_id": r.get(SHEEP_ID_COL, ""), "errors": errs})
                continue
            row = {c: ("" if pd.isna(r.get(c)) else r.get(c, "")) for c in REAL_COLS}
            row["source"] = "实测"
            if not row.get("collect_date"):
                row["collect_date"] = time.strftime("%Y-%m-%d")
            accepted.append(row)
            existing_ids.add(str(row[SHEEP_ID_COL]))

        if accepted:
            df = pd.concat([df, pd.DataFrame(accepted)], ignore_index=True)
            df.to_csv(REAL_MASTER_CSV, index=False, encoding="utf-8-sig")
            for row in accepted:
                _save_single_record(row)
        return jsonify({"ok": True, "accepted": len(accepted),
                        "rejected": rejected, "total": len(df)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/collect/list")
def api_collect_list():
    """已采集实测记录列表与统计。"""
    import pandas as pd
    try:
        df = _load_real_master()
        n = len(df)
        # 空 breeding_index 读回为 NaN：转为数值后统计已评定数，并将 NaN 置空避免 JSON 序列化失败
        bi = pd.to_numeric(df["breeding_index"], errors="coerce") if n else None
        labeled = int(bi.notna().sum()) if n else 0
        if n:
            tail = df.tail(50).iloc[::-1].astype(object)
            records = tail.where(tail.notna(), "").to_dict(orient="records")
        else:
            records = []
        return jsonify({
            "total": n, "labeled": labeled,
            "records": records,
            "file": str(REAL_MASTER_CSV),
            "collector": C.DATA_COLLECTOR,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：体尺估计 ========================
@app.route("/api/body", methods=["POST"])
def api_body():
    """体尺参数估计：输入日增重和胎次，返回10项体尺预测。

    请求体（JSON）
    --------------
    {
      "daily_gain_g": 280,   # 日增重(克/天)
      "parity":       3      # 胎次（第几胎，默认3）
    }

    返回（JSON）
    -----------
    {
      "measures":      {"体高": 71.2, "体长": 75.3, ...},  # 10项体尺(cm)
      "model_version": "v2"或"baseline"
    }

    推理逻辑
    --------
    1. 特征向量：[日增重, 胎次] 2维输入。
       胎次影响体尺发育：经产母羊体尺通常大于初产。
    2. 模型选择：优先 body_v2.keras（残差MLP），降级到 body_regressor.keras。
    3. 模型输出为10维标准化值，需反标准化：
       近似公式 measure = raw×15 + 70，映射到约55-85cm区间（藏羊典型体尺范围）。
    4. 返回10项体尺名称→预测值的字典。
    """
    try:
        import numpy as np
        data = request.get_json(force=True)
        daily_gain = float(data.get("daily_gain_g", 200))
        parity = float(data.get("parity", 3))
        arr = np.array([[daily_gain, parity]], dtype=np.float32)  # (1, 2)

        # 模型选择：优先v2（残差MLP），降级到基线
        model_path = C.MODEL_DIR / "body_v2.keras"
        if not model_path.exists():
            model_path = C.MODEL_DIR / "body_regressor.keras"
        if not model_path.exists():
            return jsonify({"error": "模型未训练，请先运行训练"}), 500

        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path))
        raw = model.predict(arr, verbose=0)[0]  # (10,) 标准化输出

        # 反标准化（近似）：乘以标准差+均值还原到cm单位
        measures = {}
        for i, name in enumerate(C.KEYPOINT_NAMES):
            measures[name] = round(float(raw[i]) * 15 + 70, 2)
        return jsonify({
            "measures": measures,
            "model_version": "v2" if "v2" in str(model_path) else "baseline",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：实验对比 ========================
# 以下4个路由构成 A/B 对比实验的完整接口：
#   status  → 检查是否已有结果
#   run     → 启动实验（后台子进程）
#   results → 获取完整报告（指标+推理链+可解释性）
#   metrics → 获取指标对比表（CSV格式数据）

@app.route("/api/experiment/status")
def api_experiment_status():
    """检查实验结果是否存在。

    无请求参数。

    返回（JSON）
    -----------
    有结果: {"available": True, "report": {...完整报告对象...}}
    无结果: {"available": False}

    推理逻辑
    --------
    前端打开"算法改进对比"模态框时先调用此接口，
    若已有实验结果则直接展示，避免用户重复运行。
    """
    report_path = C.ROOT_DIR / "results" / "experiment_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        return jsonify({"available": True, "report": report})
    return jsonify({"available": False})


@app.route("/api/experiment/run", methods=["POST"])
def api_experiment_run():
    """启动 A/B 对比实验（后台子进程异步执行）。

    请求体（JSON，可选）
    --------------------
    {
      "epochs": 10,       # 训练轮数（默认10）
      "task":   "all"     # 实验任务：all/breed/behavior/body/milk/breeding
    }

    返回（JSON）
    -----------
    {
      "started": True,
      "pid":     子进程ID,
      "message": "实验已启动...请稍后查看结果。"
    }
    失败: {"error": "..."}, 500

    推理逻辑
    --------
    1. 使用 subprocess.Popen 异步启动 experiments.py，
       不阻塞 HTTP 响应——立即返回"已启动"消息。
    2. 前端收到响应后启动轮询：每5秒调用 /api/experiment/results
       检查结果文件是否更新，直到获取到新结果或超时。
    3. 子进程在后台完成5个任务的基线/改进模型训练、评估和报告生成。
    """
    data = request.get_json(force=True) if request.data else {}
    epochs = data.get("epochs", C.TRAIN_DEFAULTS["epochs"])
    task = data.get("task", "all")
    try:
        # 构建命令行：python experiments.py --epochs N --task T
        cmd = [sys.executable, "experiments.py", "--epochs", str(epochs),
               "--task", task]
        # 异步启动子进程（stdout/stderr合并捕获，UTF-8编码）
        proc = subprocess.Popen(cmd, cwd=str(C.ROOT_DIR),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8")
        return jsonify({"started": True, "pid": proc.pid,
                        "message": f"实验已启动（epochs={epochs}, task={task}），"
                                    f"请稍后查看结果。"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/experiment/results")
def api_experiment_results():
    """获取完整的实验报告。

    无请求参数。

    返回（JSON）
    -----------
    成功: experiments.py 生成的完整 experiment_report.json 内容，包含：
      - meta: 模型/划分/种子/改进算法列表
      - tasks[]: 每个任务的指标、推理链(6步)、可解释性证据
    失败: {"error": "暂无实验结果，请先运行实验"}, 404

    推理逻辑
    --------
    前端轮询此接口等待实验完成。结果文件由 experiments.py 在
    所有任务跑完后写入 results/experiment_report.json。
    前端获取后渲染为指标对比表、推理链条和可解释性证据三个区域。
    """
    report_path = C.ROOT_DIR / "results" / "experiment_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "暂无实验结果，请先运行实验"}), 404


@app.route("/api/experiment/metrics")
def api_experiment_metrics():
    """获取指标对比表（CSV格式数据转JSON）。

    无请求参数。

    返回（JSON）
    -----------
    {"data": [{任务, 指标, 基线, 改进, 提升}, ...]}

    推理逻辑
    --------
    读取 results/metrics_comparison.csv（UTF-8-SIG编码，兼容Excel中文），
    转为记录列表返回。前端可用于快速展示指标对比表格。
    """
    csv_path = C.ROOT_DIR / "results" / "metrics_comparison.csv"
    if csv_path.exists():
        import pandas as pd
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        return jsonify({"data": df.to_dict(orient="records")})
    return jsonify({"error": "暂无指标对比数据"}), 404


# ======================== API：训练 ========================
# 训练子进程状态（供 /api/train/run、/api/train/status、/api/train/stop 共享）
_TRAIN_STATE = {"proc": None, "log_path": None, "log_file": None,
                "model": None, "epochs": None, "started_at": None}
TRAIN_LOG_DIR = C.ROOT_DIR / "logs"


def _train_running():
    proc = _TRAIN_STATE["proc"]
    return proc is not None and proc.poll() is None


@app.route("/api/train/run", methods=["POST"])
def api_train_run():
    """启动模型训练（后台子进程异步执行）。

    请求体（JSON，可选）
    --------------------
    {
      "epochs": 10,       # 训练轮数（默认10）
      "batch_size": 16,   # 批大小（默认16）
      "model":  "all"    # 训练模型：all/breed/behavior/body/milk/breeding
    }

    返回（JSON）
    -----------
    {
      "started": True,
      "pid":     子进程ID,
      "log":     训练日志文件路径,
      "message": "训练已启动..."
    }

    推理逻辑
    --------
    与实验运行类似，异步启动 train.py 子进程，stdout/stderr 写入
    logs/train_*.log，前端通过 /api/train/status 轮询日志尾部与轮次进度。
    训练完成后模型权重保存到 models/*.keras，
    后续品种识别、行为分析等推理接口会自动加载新训练的模型。
    """
    data = request.get_json(force=True) if request.data else {}
    epochs = data.get("epochs", C.TRAIN_DEFAULTS["epochs"])
    batch_size = data.get("batch_size", C.TRAIN_DEFAULTS["batch_size"])
    model = data.get("model", "all")
    if _train_running():
        return jsonify({"error": "已有训练任务在运行，请等待完成或先停止"}), 409
    if model not in {"all", "breed", "behavior", "body", "milk", "breeding"}:
        return jsonify({"error": f"不支持的训练任务：{model}"}), 400
    try:
        epochs = max(1, min(100, int(epochs)))
        batch_size = max(1, int(batch_size))
        TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = TRAIN_LOG_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
        cmd = [sys.executable, "train.py", "--epochs", str(epochs),
               "--batch_size", str(batch_size), "--model", model]
        log_file = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(C.ROOT_DIR),
                                stdout=log_file, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8")
        _TRAIN_STATE.update({"proc": proc, "log_path": log_path,
                             "log_file": log_file, "model": model,
                             "epochs": epochs, "started_at": time.time()})
        return jsonify({"started": True, "pid": proc.pid, "log": str(log_path),
                        "message": f"训练已启动（model={model}, epochs={epochs}, "
                                   f"batch_size={batch_size}）"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/train/status")
def api_train_status():
    """查询训练子进程状态与日志尾部。

    返回（JSON）
    -----------
    {
      "running":    True/False,
      "returncode": 进程返回码（运行中为 null）,
      "model":      当前训练任务,
      "epoch":      日志中最近一次 Epoch 序号（未开始为 null）,
      "total_epochs": 总轮次,
      "elapsed":    已运行秒数,
      "log_tail":   日志尾部最多 80 行
    }

    推理逻辑
    --------
    读取 logs/train_*.log 尾部，用正则解析 Keras 输出的 "Epoch x/y"，
    前端据此更新进度条与日志面板；进程结束后返回最终状态。
    """
    proc = _TRAIN_STATE["proc"]
    if proc is None:
        return jsonify({"running": False, "returncode": None,
                        "message": "暂无训练任务", "log_tail": ""})
    running = proc.poll() is None
    log_file = _TRAIN_STATE["log_file"]
    if not running and log_file is not None:
        try:
            log_file.close()
        except OSError:
            pass
        _TRAIN_STATE["log_file"] = None

    log_tail, epoch, total = "", None, _TRAIN_STATE["epochs"]
    log_path = _TRAIN_STATE["log_path"]
    if log_path is not None and log_path.exists():
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        log_tail = "".join(lines[-80:])
        for line in reversed(lines):
            m = re.search(r"Epoch\s+(\d+)\s*/\s*(\d+)", line)
            if m:
                epoch, total = int(m.group(1)), int(m.group(2))
                break

    return jsonify({
        "running": running,
        "returncode": proc.poll(),
        "model": _TRAIN_STATE["model"],
        "epoch": epoch,
        "total_epochs": total,
        "elapsed": round(time.time() - (_TRAIN_STATE["started_at"] or time.time())),
        "log_tail": log_tail,
    })


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    """终止当前训练子进程。"""
    proc = _TRAIN_STATE["proc"]
    if proc is None or proc.poll() is not None:
        return jsonify({"stopped": False, "message": "当前没有运行中的训练任务"})
    try:
        proc.terminate()
        return jsonify({"stopped": True, "message": "已发送终止信号"})
    except Exception as e:
        return jsonify({"stopped": False, "message": str(e)}), 500


# ======================== API：DeepSeek 配置 ========================
# 两个路由配合使用：config 读写配置，test 测试连接
@app.route("/api/deepseek/config", methods=["GET", "POST"])
def api_deepseek_config():
    """DeepSeek API 配置读写。

    GET 请求 → 读取当前配置
    ------------------------
    返回: {
      "api_key":      API密钥（明文，前端用于填充表单），
      "base_url":     API基础URL,
      "model":        模型名称（如 deepseek-chat）,
      "is_connected": 是否已配置（bool）
    }

    POST 请求 → 保存配置
    ---------------------
    请求体: {"api_key": "sk-xxx", "base_url": "...", "model": "..."}
    返回:   {"saved": True}

    推理逻辑
    --------
    配置持久化到 configs/deepseek.json（由 src.deepseek_qa.save_api_config 处理）。
    前端设置面板的"保存配置"按钮调用 POST，
    页面加载时调用 GET 填充表单并更新连接状态指示器。
    """
    if request.method == "POST":
        data = request.get_json(force=True)
        from src.deepseek_qa import save_api_config
        save_api_config(
            data.get("api_key", ""),
            data.get("base_url", C.DEEPSEEK_BASE_URL),
            data.get("model", C.DEEPSEEK_MODEL),
            data.get("system_prompt"),
        )
        return jsonify({"saved": True})
    else:
        from src.deepseek_qa import load_api_config
        cfg = load_api_config()
        return jsonify({
            "api_key": cfg.get("api_key", ""),
            "base_url": cfg.get("base_url", C.DEEPSEEK_BASE_URL),
            "model": cfg.get("model", C.DEEPSEEK_MODEL),
            "system_prompt": cfg.get("system_prompt", C.DEEPSEEK_SYSTEM_PROMPT),
            "is_connected": bool(cfg.get("api_key")),
        })


@app.route("/api/deepseek/test", methods=["POST"])
def api_deepseek_test():
    """测试 DeepSeek API 连接是否可用。

    无请求参数（使用已保存的配置）。

    返回（JSON）
    -----------
    {"success": true/false, "message": "连接成功/失败原因"}

    推理逻辑
    --------
    调用 src.deepseek_qa.test_connection()，内部向 DeepSeek API
    发送一条简单请求，检查返回是否正常。
    前端设置面板的"测试连接"按钮调用此接口。
    """
    try:
        from src.deepseek_qa import test_connection
        ok, msg = test_connection()
        return jsonify({"success": ok, "message": msg})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


# ======================== API：数据流水线 ========================
# 两个路由：status 检查数据集是否已构建，run 启动流水线
@app.route("/api/pipeline/status")
def api_pipeline_status():
    """检查数据集是否已构建。

    无请求参数。

    返回（JSON）
    -----------
    已构建: {"available": True, "meta": {...数据集元信息...}}
    未构建: {"available": False}

    推理逻辑
    --------
    检查 data/processed/dataset_meta.json 是否存在。
    该文件由数据流水线在完成清洗、划分、落盘后生成。
    前端据此判断是否需要先运行流水线。
    """
    meta_path = C.PROCESSED_DIR / "dataset_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return jsonify({"available": True, "meta": json.load(f)})
    return jsonify({"available": False})


@app.route("/api/pipeline/run", methods=["POST"])
def api_pipeline_run():
    """启动数据流水线（后台子进程）。

    无请求参数。

    返回（JSON）
    -----------
    {"started": True, "pid": 子进程ID}

    推理逻辑
    --------
    异步执行 src.data_pipeline.run_pipeline()：
    1. 汇总 raw 目录下的6类原始数据（3表格+图像+点云+标注JSON）
    2. 数据清洗（去重/缺失填充/3σ异常截断/类型统一）
    3. 按 70/20/10 划分训练/验证/测试集
    4. 落盘到 data/processed/ 并生成 dataset_meta.json
    """
    try:
        cmd = [sys.executable, "-c",
               "from src.data_pipeline import run_pipeline; run_pipeline()"]
        proc = subprocess.Popen(cmd, cwd=str(C.ROOT_DIR),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8")
        return jsonify({"started": True, "pid": proc.pid})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：模型列表 ========================
@app.route("/api/models")
def api_models():
    """列出 models/ 目录下所有已训练的模型文件。

    无请求参数。

    返回（JSON）
    -----------
    {
      "models": [
        {"name": "breed_cnn_v2.keras", "size_kb": 156.3, "version": "v2(改进)"},
        {"name": "breed_cnn.keras", "size_kb": 120.5, "version": "baseline(基线)"},
        ...
      ],
      "dir": 模型目录路径
    }

    推理逻辑
    --------
    扫描 models/*.keras，按文件名排序。
    文件名含 "v2" 的标记为改进版，否则为基线版。
    前端可用于展示已训练模型清单、文件大小和版本。
    """
    models = []
    for f in sorted(C.MODEL_DIR.glob("*.keras")):
        models.append({
            "name": f.name,
            "size_kb": round(f.stat().st_size / 1024, 1),
            "version": ("v3(迁移学习)" if "v3" in f.name
                        else "v2(改进)" if "v2" in f.name
                        else "baseline(基线)"),
        })
    return jsonify({"models": models, "dir": str(C.MODEL_DIR)})


# ======================== API：多视角数据上传 ========================
# 支持上传 RGB-D 点云数据（.npy/.ply/.pcd）和 RGB 图像
# 存储到 data/raw/multiview/{view_mode}/{sheep_id}/ 目录

@app.route("/api/multiview/upload", methods=["POST"])
def api_multiview_upload():
    """多视角数据上传接口。

    请求体（multipart/form-data）
    -----------------------------
    files: 多个文件（.npy 点云 / .ply / .pcd / .png / .jpg）
    view_mode: "2"/"3"/"8"  视角模式
    sheep_id: 羊只编号（如 "QH-001"）
    view_name: 当前视角名称（如 "front"/"left"/"top"）

    返回（JSON）
    -----------
    {
      "uploaded": True,
      "sheep_id": 编号,
      "view_mode": 视角模式,
      "view_name": 视角名,
      "files": [{"name": 文件名, "size_kb": 大小, "type": 类型}, ...],
      "saved_dir": 存储路径
    }

    数据标准与要求
    --------------
    1. 点云文件：.npy（N×3或N×6 float32）、.ply、.pcd 格式
    2. RGB图像：.jpg/.png，分辨率≥640×480
    3. 深度图：.png（16bit）或 .npy（H×W float32，单位米）
    4. 文件命名：{sheep_id}_{view_name}_{type}.{ext}
    5. 视角模式：双视角(front,side) / 三视角(left,top,right) / 八视角(8方位)
    """
    try:
        view_mode = request.form.get("view_mode", "3")
        sheep_id = request.form.get("sheep_id", "unknown")
        view_name = request.form.get("view_name", "view")
        files = request.files.getlist("files")

        if not files:
            return jsonify({"error": "未上传任何文件"}), 400

        # 创建存储目录
        view_map = {"2": "two_view", "3": "three_view", "8": "eight_view"}
        subdir = view_map.get(view_mode, "three_view")
        save_dir = C.RAW_DIR / "multiview" / subdir / sheep_id
        save_dir.mkdir(parents=True, exist_ok=True)

        uploaded = []
        for f in files:
            if not f or not f.filename:
                continue
            # 安全文件名
            safe_name = f"{sheep_id}_{view_name}_{f.filename}"
            fpath = save_dir / safe_name
            f.save(str(fpath))
            uploaded.append({
                "name": safe_name,
                "size_kb": round(fpath.stat().st_size / 1024, 1),
                "type": fpath.suffix.lstrip("."),
            })

        return jsonify({
            "uploaded": True,
            "sheep_id": sheep_id,
            "view_mode": view_mode,
            "view_name": view_name,
            "files": uploaded,
            "saved_dir": str(save_dir),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/pointcloud/from_images", methods=["POST"])
def api_pointcloud_from_images():
    """多视角照片一键生成彩色点云（简化的图像→点云管线）。

    请求（multipart/form-data）
    ---------------------------
    images    : 多个图片文件，数量需与视角模式一致（按页面提示顺序）
    view_mode : "2" / "3" / "8"
    coat      : "skin" 无皮毛解剖结构（默认） / "fleece" 有皮毛毛被表面
    sheep_id  : 可选，羊只编号（用于保存点云）

    处理流程（src/image2cloud.py）
    ---------------------------------------------------------
    照片自动修正 → 前景剪影分割 → 以剪影定标的多视角正交投影
    → 体素剪影交集雕刻（视觉外壳，无模板假设）→ 表面体素提取
    → 照片真实纹理采样 + 部位划分（羊角/头部/躯干/四肢/羊蹄）

    返回（JSON）
    -----------
    {
      "cloud":  [[x,y,z], ...]        # 重建表面点云坐标(米, Z向上)，≤2万点
      "colors": ["#a1b2c3", ...]      # 每点部位配色
      "texture_colors": ["#..."],     # 每点照片真实纹理色
      "legend": [{"part":"羊角","color":"#de9220"}...],
      "preview_png": "data:image/png;base64,..."  # 部位着色预览
      "per_view": [{"name","kind","theta","n_points"}...],
      "stats": {"n_views","raw_points","fused_points","part_counts"},
      "saved": "保存路径(提供了sheep_id时)"
    }
    """
    try:
        import base64
        import numpy as np
        from src.image2cloud import (
            images_to_pointcloud, render_preview, decode_upload, view_layout,
            PART_COLORS_RGB, PART_LABELS)

        view_mode = int(request.form.get("view_mode", 3))
        coat = request.form.get("coat", "skin")
        if coat not in ("skin", "fleece"):
            coat = "skin"
        sheep_id = request.form.get("sheep_id", "").strip()
        files = request.files.getlist("images")
        expect = len(view_layout(view_mode))
        if len(files) != expect:
            return jsonify({
                "error": f"{view_mode}视角模式需要 {expect} 张照片，"
                         f"实际收到 {len(files)} 张"}), 400

        images = []
        for f in files:
            img = decode_upload(f.read())
            if img is None:
                return jsonify({"error": f"无法解析图片：{f.filename}"}), 400
            images.append(img)

        result = images_to_pointcloud(images, view_mode=view_mode, coat=coat)
        cloud = result["cloud"]
        tex = result.get("texture_colors")

        # 返回上限 2 万点（均匀抽样），控制 JSON 体积；保存的文件仍为全量
        MAX_RETURN = 20000
        if len(cloud) > MAX_RETURN:
            sel = np.linspace(0, len(cloud) - 1, MAX_RETURN).astype(int)
            cloud = cloud[sel]
            if tex is not None:
                tex = tex[sel]

        # 组装前端数据：坐标 + 每点部位配色 + 每点照片纹理色
        xyz = np.round(cloud[:, :3], 4)
        rgb = cloud[:, 3:6].astype(int)
        colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]
        texture_colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in tex] \
            if tex is not None else []

        # 渲染预览图（base64）：传入法向做光照着色，得到实心高质量预览
        b64 = base64.b64encode(
            render_preview(result["cloud"], normals=result.get("normals"))).decode()

        resp = {
            "cloud": xyz.tolist(),
            "colors": colors,
            "texture_colors": texture_colors,
            "legend": [{"part": PART_LABELS[k],
                        "color": "#%02x%02x%02x" % PART_COLORS_RGB[k]}
                       for k in ("horn", "head", "neck", "torso", "limbs", "hoof")],
            "preview_png": f"data:image/png;base64,{b64}",
            "per_view": result["per_view"],
            "stats": result["stats"],
        }

        # 可选：保存点云到多视角目录（保存全量点云，与既有数据流兼容）
        if sheep_id:
            save_dir = C.RAW_DIR / "multiview" / "generated" / sheep_id
            save_dir.mkdir(parents=True, exist_ok=True)
            fp = save_dir / "fused_cloud.npy"
            np.save(fp, result["cloud"])
            resp["saved"] = str(fp)

        return jsonify(resp)
    except Exception as e:
        return _err(str(e))


@app.route("/api/pointcloud/carcass_cuts")
def api_pointcloud_carcass_cuts():
    """白藏羊屠宰分割点云：无皮毛解剖模型 + 胴体八分割部位着色。

    依据《羊肉分割技术规范》(NY/T 1564) 与青海藏羊胴体特点，在规范体尺
    无皮毛解剖点云上划分 颈/肩/肋/腰/臀/胸腹/前腿/后腿 八个分割部位，
    用于屠宰分割标准的科普讲解与现场演示。

    返回（JSON）
    -----------
    {
      "cloud":  [[x,y,z], ...]     # ≤2万点（均匀抽样）
      "labels": [int, ...]         # 0=头/尾/蹄(非分割区)，1~8=分割部位
      "cuts":   [{id,name,color,pos,use,n_points}...],   # 部位元信息
      "n_points": 全量点数,
      "preview_png": "data:image/png;base64,..."
    }
    """
    try:
        import base64
        import numpy as np
        from src.image2cloud import carcass_cuts_cloud, render_preview, _CARCASS_CUTS

        cloud, labels, normals = carcass_cuts_cloud()
        b64 = base64.b64encode(render_preview(cloud, normals=normals)).decode()

        MAX_RETURN = 20000
        sel = np.linspace(0, len(cloud) - 1, MAX_RETURN).astype(int)
        xyz = np.round(cloud[sel, :3], 4)
        lab = labels[sel].astype(int)
        cuts = [dict(c, n_points=int((labels == c["id"]).sum()))
                for c in _CARCASS_CUTS]
        return jsonify({
            "cloud": xyz.tolist(),
            "labels": lab.tolist(),
            "cuts": cuts,
            "n_points": int(len(cloud)),
            "preview_png": f"data:image/png;base64,{b64}",
        })
    except Exception as e:
        return _err(str(e))


@app.route("/api/multiview/list")
def api_multiview_list():
    """列出已上传的多视角数据。

    查询参数：view_mode=2/3/8

    返回：{sheeps: [{sheep_id, views: [{name, files: [...]}]}]}
    """
    try:
        view_mode = request.args.get("view_mode", "3")
        view_map = {"2": "two_view", "3": "three_view", "8": "eight_view"}
        subdir = view_map.get(view_mode, "three_view")
        base = C.RAW_DIR / "multiview" / subdir

        sheeps = []
        if base.exists():
            for sheep_dir in sorted(base.iterdir()):
                if not sheep_dir.is_dir():
                    continue
                views = []
                for f in sorted(sheep_dir.iterdir()):
                    if f.is_file():
                        views.append({
                            "name": f.name,
                            "size_kb": round(f.stat().st_size / 1024, 1),
                            "type": f.suffix.lstrip("."),
                        })
                sheeps.append({
                    "sheep_id": sheep_dir.name,
                    "files": views,
                })
        return jsonify({"sheeps": sheeps, "view_mode": view_mode,
                        "base_dir": str(base)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ======================== API：点云处理管线 ========================
# 调用 src/pointcloud.py 的完整6步管线

@app.route("/api/pointcloud/process", methods=["POST"])
def api_pointcloud_process():
    """运行点云处理管线（6步：配准→背景移除→RANSAC→DBSCAN→去噪→体尺估计）。

    请求体（JSON）
    --------------
    {
      "sheep_id":  "QH-001",     # 羊只编号
      "view_mode": 3,            # 视角数(2/3/8)
      "steps":     ["all"]       # 执行步骤，默认全部
    }

    返回（JSON）
    -----------
    {
      "sheep_id":     编号,
      "n_views":      视角数,
      "step_results": {
        "registration": {"fused_points": 融合后点数},
        "background":   {"remaining": 去背景后点数},
        "ground":       {"ground_points": 地面点数, "remaining": 去地面后点数},
        "clustering":   {"main_cluster": 主簇点数, "n_clusters": 簇数},
        "denoising":    {"clean_points": 去噪后点数},
        "measures":     {"体高": 值, "体长": 值, ...}  # 10项体尺
      },
      "total_points": 最终点数,
      "mesh":         {vertices/faces} 或 null
    }
    """
    try:
        import numpy as np
        data = request.get_json(force=True)
        sheep_id = data.get("sheep_id", "QH-001")
        view_mode = int(data.get("view_mode", 3))

        from src.pointcloud import (
            load_multiview, register_views,
            ransac_ground_plane, cluster_sheep, statistical_denoise,
            tsdf_fuse, marching_cubes, estimate_keypoints_and_measures,
            voxel_downsample
        )

        step_results = {}

        # Step 1: 多视角加载与配准
        pcs, vnames = load_multiview(sheep_id, view_mode)
        if not pcs:
            # 无上传数据时生成示例数据并加载
            from src.sample_data import generate_pointclouds
            generate_pointclouds(n_views=view_mode)
            pcs, vnames = load_multiview("QL001", view_mode)

        fused = register_views(pcs)
        step_results["registration"] = {
            "n_views": len(pcs), "view_names": list(vnames),
            "fused_points": int(len(fused)),
        }

        # Step 2/3: 背景移除 + RANSAC 地面检测（一次完成，避免重复剔除伤及腿部）
        ground_mask, (normal, d) = ransac_ground_plane(fused)
        after_ground = fused[~ground_mask]
        step_results["background"] = {
            "input": int(len(fused)), "remaining": int(len(after_ground)),
        }
        step_results["ground"] = {
            "ground_points": int(ground_mask.sum()),
            "remaining": int(len(after_ground)),
            "plane_normal": [round(float(x), 4) for x in normal],
        }

        # Step 4: DBSCAN 聚类
        main_cluster, labels = cluster_sheep(after_ground)
        n_clusters = int(labels.max() + 1) if len(labels) > 0 else 0
        step_results["clustering"] = {
            "main_cluster": int(len(main_cluster)),
            "n_clusters": n_clusters,
        }

        # Step 5: 统计去噪
        clean_pc = statistical_denoise(main_cluster)
        step_results["denoising"] = {
            "input": int(len(main_cluster)), "clean_points": int(len(clean_pc)),
        }

        # Step 6: 体尺估计
        measures = estimate_keypoints_and_measures(clean_pc)
        # 返回结构: {"measures_cm": {...}, "keypoints_xyz": {...}}
        measures_cm = measures.get("measures_cm", {})
        if not measures_cm:
            # 兼容旧格式
            measures_cm = {k: round(float(v) * 100, 2) for k, v in measures.items()
                           if isinstance(v, (int, float, np.floating))}
        step_results["measures"] = measures_cm

        # 附加：TSDF融合+Marching Cubes（可选）
        mesh = None
        try:
            tsdf, grid_info, wsum = tsdf_fuse(clean_pc)
            mesh = marching_cubes(tsdf, grid_info)
            if mesh:
                mesh = {
                    "n_vertices": mesh["n_vertices"],
                    "n_faces": mesh["n_faces"],
                }
        except Exception:
            pass

        return jsonify({
            "sheep_id": sheep_id, "n_views": view_mode,
            "step_results": step_results,
            "total_points": int(len(clean_pc)),
            "mesh": mesh,
        })
    except Exception as e:
        return _err(str(e))


@app.route("/api/pointcloud/batch_reconstruct", methods=["POST"])
def api_pointcloud_batch_reconstruct():
    """三视角批量重建：遍历 three_view 目录下所有羊只，输出10项体尺汇总。

    请求体（JSON，均可选）
    ----------------------
    {"skip_mesh": true,   # 默认跳过TSDF+Marching Cubes（CPU提速）
     "voxel": 0.03,       # ICP前体素降采样尺寸
     "save_dataset": false}  # true时额外将体尺表按70/20/10落盘 data/processed/

    返回
    ----
     {"rows": [{sheep_id, measures_cm, keypoints_xyz, clean_points, ...}],
     "n_sheep": int, "elapsed_sec": float,
     "dataset": {n_samples, split, files}  # save_dataset=true 时附加
    }
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        skip_mesh = bool(data.get("skip_mesh", True))
        voxel = float(data.get("voxel", 0.03))
        save_dataset = bool(data.get("save_dataset", False))

        from src.pointcloud import batch_reconstruct
        result = batch_reconstruct(n_views=3, voxel=voxel, skip_mesh=skip_mesh)

        resp = dict(result)
        if save_dataset:
            from src.data_pipeline import build_body_measure_dataset
            resp["dataset"] = build_body_measure_dataset(result["rows"])
        return jsonify(resp)
    except Exception as e:
        return _err(str(e))


@app.route("/api/pointcloud/demo")
def api_pointcloud_demo():
    """使用示例数据运行点云处理管线演示（无需上传数据）。

    查询参数
    --------
    view_mode : int, 默认3，可选 2/3/8（八视角重建用 8）
    sheep_id  : str, 默认 "QL001"

    返回与 /api/pointcloud/process 相同结构的 JSON（另含 points 融合点云与 view_mode）。
    """
    try:
        import numpy as np
        from src.pointcloud import (
            load_multiview, register_views,
            ransac_ground_plane, cluster_sheep, statistical_denoise,
            tsdf_fuse, marching_cubes, estimate_keypoints_and_measures,
        )

        # 生成示例数据并加载指定羊只（支持 view_mode 参数，默认三视角）
        view_mode = int(request.args.get("view_mode", 3))
        sheep_id = request.args.get("sheep_id", "QL001")
        _ensure_view_data(view_mode)
        pcs, vnames = load_multiview(sheep_id, view_mode)
        if not pcs:
            sheep_id = "QL001"
            pcs, vnames = load_multiview(sheep_id, view_mode)
        step_results = {}

        # Step 1: 配准
        fused = register_views(pcs)
        step_results["registration"] = {"n_views": view_mode, "fused_points": int(len(fused))}

        # Step 2/3: 背景移除 + RANSAC 地面检测（一次完成，避免重复剔除伤及腿部）
        ground_mask, (normal, d) = ransac_ground_plane(fused)
        after_ground = fused[~ground_mask]
        step_results["background"] = {"input": int(len(fused)), "remaining": int(len(after_ground))}
        step_results["ground"] = {"ground_points": int(ground_mask.sum()),
                                  "remaining": int(len(after_ground))}

        # Step 4: DBSCAN
        main_cluster, labels = cluster_sheep(after_ground)
        step_results["clustering"] = {"main_cluster": int(len(main_cluster)),
                                       "n_clusters": int(labels.max()+1) if len(labels)>0 else 0}

        # Step 5: 去噪
        clean_pc = statistical_denoise(main_cluster)
        step_results["denoising"] = {"input": int(len(main_cluster)), "clean_points": int(len(clean_pc))}

        # Step 6: 体尺
        measures = estimate_keypoints_and_measures(clean_pc)
        measures_cm = measures.get("measures_cm", {})
        if not measures_cm:
            measures_cm = {k: round(float(v) * 100, 2) for k, v in measures.items()
                           if isinstance(v, (int, float, np.floating))}
        step_results["measures"] = measures_cm

        # 网格提取
        mesh = None
        try:
            tsdf, grid_info, _ = tsdf_fuse(clean_pc)
            mesh = marching_cubes(tsdf, grid_info)
            if mesh:
                mesh = {"n_vertices": mesh["n_vertices"], "n_faces": mesh["n_faces"]}
        except Exception:
            pass

        return jsonify({
            "sheep_id": sheep_id,
            "view_mode": view_mode,
            "n_views": view_mode,
            "step_results": step_results,
            "total_points": int(len(clean_pc)),
            "points": _sample_points(clean_pc, 5000),
            "mesh": mesh,
        })
    except Exception as e:
        return _err(str(e))


# ======================== API：点云清洗与标准化 ========================
@app.route("/api/pointcloud/clean", methods=["POST"])
def api_pointcloud_clean():
    """上传点云文件并执行清洗标准化管线。

    请求体（multipart/form-data）
    -----------------------------
    file        : 点云文件（.npy/.ply/.pcd）
    voxel       : 体素降采样尺寸（米，默认0.02，0表示跳过）
    denoise_k   : 统计去噪邻域点数（默认8）
    denoise_std : 离群阈值σ倍数（默认2.5）
    roi_range   : ROI半边长（米，默认2.0，0表示跳过）
    standardize : center_unit / zscore / minmax / none

    返回（JSON）
    -----------
    {
      "original_file": 原文件名, "format": 格式,
      "report": {before/after统计、6步剔除明细、标准化参数、总剔除数},
      "cleaned_file": 可下载的清洗后文件名,
      "before_points": [[x,y,z],...],  # 清洗前采样（≤2000点）
      "after_points":  [[x,y,z],...],  # 清洗后采样
    }

    推理逻辑
    --------
    上传原文件 → src.pointcloud_clean.load_pointcloud_file 解析
    → clean_pipeline 六步清洗（非法值→去重→ROI→去噪→降采样→标准化）
    → 清洗结果落盘 data/processed/cleaned_pointclouds/*_cleaned.npy
    → 返回统计报告与前后采样点（供前端3D对比图）。
    """
    try:
        import numpy as np
        from src.pointcloud_clean import (
            load_pointcloud_file, clean_pipeline, save_cleaned, CLEAN_DIR
        )
        import tempfile

        f = request.files.get("file")
        if not f:
            return jsonify({"error": "未上传点云文件"}), 400

        # 参数解析
        voxel = float(request.form.get("voxel", 0.02))
        denoise_k = int(request.form.get("denoise_k", 8))
        denoise_std = float(request.form.get("denoise_std", 2.5))
        roi_range = float(request.form.get("roi_range", 2.0))
        standardize = request.form.get("standardize", "center_unit")

        # 保存上传原文件到临时目录再解析
        upload_dir = C.RAW_DIR / "multiview" / "clean_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        orig_path = upload_dir / f.filename
        f.save(str(orig_path))

        # 解析
        pc_raw, fmt = load_pointcloud_file(orig_path)
        before_sample = _sample_points(pc_raw)

        # 清洗标准化
        result = clean_pipeline(
            pc_raw, voxel=voxel, denoise_k=denoise_k,
            denoise_std=denoise_std, roi_range=roi_range,
            standardize=standardize,
        )
        pc_clean = result["clean"]
        report = result["report"]

        # 落盘
        out_name, _ = save_cleaned(pc_clean, f.filename)
        after_sample = _sample_points(pc_clean)

        return jsonify({
            "original_file": f.filename,
            "format": fmt,
            "report": report,
            "cleaned_file": out_name,
            "download_url": f"/api/pointcloud/clean/download?name={out_name}",
            "before_points": before_sample,
            "after_points": after_sample,
        })
    except Exception as e:
        return _err(str(e))


@app.route("/api/pointcloud/clean/list")
def api_pointcloud_clean_list():
    """列出已清洗的点云文件（文件名、大小、清洗时间）。"""
    from src.pointcloud_clean import CLEAN_DIR
    files = []
    if CLEAN_DIR.exists():
        for fp in sorted(CLEAN_DIR.glob("*.npy")):
            files.append({
                "name": fp.name,
                "size_kb": round(fp.stat().st_size / 1024, 1),
                "time": time.strftime("%Y-%m-%d %H:%M",
                                      time.localtime(fp.stat().st_mtime)),
                "download_url": f"/api/pointcloud/clean/download?name={fp.name}",
            })
    return jsonify({"files": files, "dir": str(CLEAN_DIR)})


@app.route("/api/pointcloud/clean/download")
def api_pointcloud_clean_download():
    """下载清洗后的 .npy 点云文件。

    查询参数：name=文件名（仅允许 CLEAN_DIR 内的 .npy，防目录穿越）
    """
    from src.pointcloud_clean import CLEAN_DIR
    name = request.args.get("name", "")
    fp = (CLEAN_DIR / name).resolve()
    # 安全校验：解析后的绝对路径必须仍在 CLEAN_DIR 内
    if not str(fp).startswith(str(CLEAN_DIR.resolve())) or fp.suffix != ".npy":
        return jsonify({"error": "非法文件名"}), 400
    if not fp.exists():
        return jsonify({"error": "文件不存在"}), 404
    return send_file(str(fp), as_attachment=True, download_name=fp.name)


# ======================== API：点云可视化 ========================
def _ensure_view_data(view_mode):
    """确保指定视角模式的示例点云已生成（幂等，仅目录不存在时生成）。"""
    base = C.POINTCLOUD_DIR / {2: "two_view", 3: "three_view", 8: "eight_view"}.get(view_mode, "three_view")
    if not any(base.glob("*.npy")):
        from src.sample_data import generate_pointclouds
        generate_pointclouds(n_views=view_mode)
    return base


def _sample_points(pc, cap=2000, seed=42):
    """对点云随机降采样并保留4位小数，控制HTTP响应体大小。

    参数
    ----
    pc  : ndarray (N,3) 原始点云
    cap : int 每类最大返回点数（默认2000，前端渲染流畅）
    seed: int 随机种子，保证多次采样结果一致

    返回：[[x,y,z], ...] 嵌套列表，坐标单位米
    """
    import numpy as np
    if len(pc) > cap:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pc), cap, replace=False)
        pc = pc[idx]
    return np.round(pc, 4).tolist()


@app.route("/api/pointcloud/visualize", methods=["GET", "POST"])
def api_pointcloud_visualize():
    """点云处理管线4阶段可视化数据接口。

    请求
    ----
    GET  /api/pointcloud/visualize?demo=1          → 使用示例数据
    POST {"sheep_id": "QH-001", "view_mode": 3}    → 使用已上传数据

    返回（JSON）
    -----------
    {
      "stages": [
        {"key":"fused",   "title":"①ICP多视角配准",
         "series":[{"name":"融合点云","color":"#5b8def","points":[[x,y,z],...]}]},
        {"key":"ground",  "title":"②RANSAC地面检测",
         "series":[
            {"name":"地面点(已剔除)","color":"#b0b0b0",...},
            {"name":"羊只前景","color":"#2e7d5b",...}]},
        {"key":"cluster", "title":"③DBSCAN聚类",
         "series":[
            {"name":"羊只主体簇","color":"#2e7d5b",...},
            {"name":"离群点(已剔除)","color":"#e74c3c",...}]},
        {"key":"clean",   "title":"④统计去噪+关键点",
         "series":[
            {"name":"最终点云","color":"#2e7d5b",...},
            {"name":"10关键点","color":"#ff9800","points":[...],"large":true}]}
      ],
      "measures": {10项体尺cm},
      "mesh": {"n_vertices","n_faces"},
      "stats": {各阶段点数统计}
    }

    推理逻辑
    --------
    完整运行 src/pointcloud.py 的6步管线，保存每步中间结果，
    对每类点随机降采样至≤2000点（保证前端渲染流畅），
    关键点从 estimate_keypoints_and_measures 返回的 keypoints_xyz 提取。
    前端 ECharts-GL scatter3D 将4阶段渲染为2×2的3D散点图。
    """
    try:
        import numpy as np
        from src.pointcloud import (
            load_multiview, register_views,
            ransac_ground_plane, cluster_sheep, statistical_denoise,
            tsdf_fuse, marching_cubes, estimate_keypoints_and_measures,
        )

        # 输入：GET demo 参数 或 POST sheep_id/view_mode
        if request.method == "GET":
            use_demo = request.args.get("demo", "1") != "0"
            sheep_id, view_mode = "QL001", 3
        else:
            data = request.get_json(force=True)
            use_demo = False
            sheep_id = data.get("sheep_id", "QL001")
            view_mode = int(data.get("view_mode", 3))

        pcs, vnames = load_multiview(sheep_id, view_mode)
        if not pcs:
            from src.sample_data import generate_pointclouds
            generate_pointclouds(n_views=view_mode)
            pcs, vnames = load_multiview("QL001", view_mode)

        # —— Step1: ICP多视角配准 ——
        fused = register_views(pcs)

        # —— Step2: RANSAC地面检测（直接在融合点云上一次完成） ——
        ground_mask, _ = ransac_ground_plane(fused)
        ground_pts = fused[ground_mask]
        foreground = fused[~ground_mask]

        # —— Step3: DBSCAN聚类（主体簇 vs 离群点） ——
        from sklearn.cluster import DBSCAN
        labels = DBSCAN(eps=0.08, min_samples=8).fit_predict(foreground)
        if labels.max() >= 0:
            sizes = np.bincount(labels[labels >= 0])
            main_id = int(np.argmax(sizes))
            main_mask = labels == main_id
        else:
            main_mask = np.zeros(len(foreground), dtype=bool)
        main_pts = foreground[main_mask]
        outlier_pts = foreground[~main_mask]

        # —— Step4: 统计去噪 ——
        clean_pc = statistical_denoise(main_pts)

        # —— Step5: 关键点与体尺 ——
        kp_result = estimate_keypoints_and_measures(clean_pc)
        measures_cm = kp_result.get("measures_cm", {})
        kp_dict = kp_result.get("keypoints_xyz", {})
        # 关键点序列：仅保留存在的点，坐标米
        kp_points = [v for v in kp_dict.values() if v is not None]

        # —— Step6: TSDF + Marching Cubes ——
        mesh = None
        try:
            tsdf, grid_info, _ = tsdf_fuse(clean_pc)
            m = marching_cubes(tsdf, grid_info)
            if m:
                mesh = {"n_vertices": m["n_vertices"], "n_faces": m["n_faces"]}
        except Exception:
            pass

        # 组装4阶段数据（每类降采样≤2000点）
        stages = [
            {
                "key": "fused", "title": "① ICP多视角配准",
                "series": [{
                    "name": f"融合点云（{len(fused)}点）",
                    "color": "#5b8def", "points": _sample_points(fused),
                }],
            },
            {
                "key": "ground", "title": "② RANSAC地面检测",
                "series": [
                    {"name": f"地面点·已剔除（{len(ground_pts)}点）",
                     "color": "#b0b0b0", "points": _sample_points(ground_pts)},
                    {"name": f"羊只前景（{len(foreground)}点）",
                     "color": "#2e7d5b", "points": _sample_points(foreground)},
                ],
            },
            {
                "key": "cluster", "title": "③ DBSCAN密度聚类",
                "series": [
                    {"name": f"羊只主体簇（{len(main_pts)}点）",
                     "color": "#2e7d5b", "points": _sample_points(main_pts)},
                    {"name": f"离群点·已剔除（{len(outlier_pts)}点）",
                     "color": "#e74c3c", "points": _sample_points(outlier_pts)},
                ],
            },
            {
                "key": "clean", "title": "④ 统计去噪 + 关键点",
                "series": [
                    {"name": f"最终羊只点云（{len(clean_pc)}点）",
                     "color": "#2e7d5b", "points": _sample_points(clean_pc)},
                    {"name": f"关键点（{len(kp_points)}个）",
                     "color": "#ff9800", "points": np.round(np.array(kp_points), 4).tolist(),
                     "large": True},
                ],
            },
        ]

        return jsonify({
            "sheep_id": sheep_id if not use_demo else "demo",
            "view_mode": view_mode,
            "stages": stages,
            "measures": measures_cm,
            "mesh": mesh,
            "stats": {
                "fused": int(len(fused)),
                "ground_removed": int(len(ground_pts)),
                "foreground": int(len(foreground)),
                "main_cluster": int(len(main_pts)),
                "outliers_removed": int(len(outlier_pts)),
                "final": int(len(clean_pc)),
            },
        })
    except Exception as e:
        return _err(str(e))


# ======================== API：点云人工分割与标记 ========================
@app.route("/api/pointcloud/segment_data", methods=["POST"])
def api_pointcloud_segment_data():
    """返回去噪后的羊只点云，供前端3D人工分割标记使用。

    请求体（JSON）
    --------------
    {"sheep_id": "QL001", "view_mode": 3, "cap": 3000}

    返回（JSON）
    -----------
     {"sheep_id", "points": [[x,y,z],...], "n_points",
     "labels_schema": ["头部","躯干","四肢","尾部"]}

    推理逻辑
    --------
    复用三视角管线前4步（ICP配准→RANSAC地面→DBSCAN聚类→统计去噪）
    得到最终羊只点云，随机降采样至 cap 点后返回（跳过TSDF/网格以提速）。
    """
    try:
        from src.pointcloud import (
            load_multiview, register_views, ransac_ground_plane,
            cluster_sheep, statistical_denoise,
        )
        data = request.get_json(force=True, silent=True) or {}
        sheep_id = data.get("sheep_id", "QL001")
        view_mode = int(data.get("view_mode", 3))
        cap = int(data.get("cap", 3000))

        pcs, _ = load_multiview(sheep_id, view_mode)
        if not pcs:
            from src.sample_data import generate_pointclouds
            generate_pointclouds(n_views=view_mode)
            pcs, _ = load_multiview("QL001", view_mode)
            sheep_id = "QL001"

        fused = register_views(pcs)
        ground_mask, _ = ransac_ground_plane(fused)
        foreground = fused[~ground_mask]
        main_pts, _ = cluster_sheep(foreground)
        clean_pc = statistical_denoise(main_pts)

        return jsonify({
            "sheep_id": sheep_id,
            "points": _sample_points(clean_pc, cap),
            "n_points": int(min(len(clean_pc), cap)),
            "labels_schema": ["头部", "躯干", "四肢", "尾部"],
        })
    except Exception as e:
        return _err(str(e))


@app.route("/api/pointcloud/segment_save", methods=["POST"])
def api_pointcloud_segment_save():
    """保存点云人工分割标记结果，落盘为标签JSON。

    请求体（JSON）
    --------------
    {"sheep_id": "QL001", "view_mode": 3,
     "points": [[x,y,z],...], "labels": [0,1,-1,...],
     "labels_schema": ["头部","躯干","四肢","尾部"], "radius": 0.05}

    返回（JSON）
    -----------
    {"path", "n_points", "stats": {各标签点数}}

    推理逻辑
    --------
    labels 与 points 严格同序，-1 表示未标注。校验等长与标签取值后，
    落盘到 data/raw/pointcloud_labels/<sheep_id>.json。
    """
    import json as _json
    from datetime import datetime
    try:
        data = request.get_json(force=True, silent=True) or {}
        sheep_id = data.get("sheep_id", "QL001")
        view_mode = int(data.get("view_mode", 3))
        points = data.get("points", [])
        labels = data.get("labels", [])
        labels_schema = data.get("labels_schema", ["头部", "躯干", "四肢", "尾部"])
        radius = float(data.get("radius", 0.05))

        if not points or len(points) != len(labels):
            return jsonify({"error": "points 与 labels 长度不一致或为空"}), 400
        n_label = len(labels_schema)
        if any((not isinstance(v, int)) or v < -1 or v >= n_label for v in labels):
            return jsonify({"error": "labels 取值非法（应为 -1 或 0..%d）" % (n_label - 1)}), 400

        stats = {"未标注": int(sum(1 for v in labels if v == -1))}
        for i, name in enumerate(labels_schema):
            stats[name] = int(sum(1 for v in labels if v == i))

        payload = {
            "sheep_id": sheep_id,
            "view_mode": view_mode,
            "collector": C.DATA_COLLECTOR,
            "split": "训练70%/验证20%/测试10%",
            "labels_schema": labels_schema,
            "n_points": len(points),
            "radius": radius,
            "points": points,
            "labels": labels,
            "exported_at": datetime.now().isoformat(),
        }
        C.POINTCLOUD_LABEL_DIR.mkdir(parents=True, exist_ok=True)
        fp = C.POINTCLOUD_LABEL_DIR / f"{sheep_id}.json"
        with open(fp, "w", encoding="utf-8") as f:
            _json.dump(payload, f, ensure_ascii=False, indent=2)
        return jsonify({"path": str(fp), "n_points": len(points), "stats": stats})
    except Exception as e:
        return _err(str(e))


# ======================== 启动 ========================
def main():
    """Flask 服务启动入口。

    命令行参数
    ----------
    --host : str, default "0.0.0.0"
        绑定地址。0.0.0.0 表示监听所有网卡，允许局域网内其他设备
        通过 IP 地址访问（如 http://192.168.1.100:5000）。
        若设为 127.0.0.1 则仅本机可访问。
    --port : int, default 5000
        监听端口号。
    --debug : flag, default False
        调试模式。开启后代码修改自动重载，适合开发调试；
        生产环境应关闭（debug 模式会执行任意代码，存在安全风险）。

    推理逻辑
    --------
    1. 解析命令行参数。
    2. 打印模型信息和访问地址（本机+局域网IP）。
    3. 调用 app.run() 启动 Flask 开发服务器。
       注意：这是 Werkzeug 开发服务器，适合开发和演示；
       生产环境建议使用 gunicorn/waitress 等 WSGI 服务器。
    """
    parser = argparse.ArgumentParser(description="祁小羊 · 智能体 Web服务")
    parser.add_argument("--host", default="0.0.0.0", help="绑定地址")
    parser.add_argument("--port", type=int, default=5000, help="端口号")
    parser.add_argument("--debug", action="store_true", help="调试模式")
    args = parser.parse_args()

    # 打印启动信息
    print("=" * 60)
    print(f"  {C.AGENT_FULL_NAME}  v{C.AGENT_VERSION}  |  Web 服务")
    print(f"  {C.AGENT_TAGLINE} · {C.AGENT_MOTTO}")
    print(f"  技术支持：{C.TECH_SUPPORT}")
    print(f"  访问地址：http://localhost:{args.port}")

    # 自动探测局域网IP，方便用户从其他设备访问
    import socket
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"  局域网IP：http://{local_ip}:{args.port}")
    except Exception:
        pass
    print("=" * 60)

    # 实时气象：后台每小时从墨迹天气读取一次
    _start_weather_hourly_refresh()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
