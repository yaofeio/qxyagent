# -*- coding: utf-8 -*-
"""自定义技能（技能库管理）

用户可创建的"通用技能"：一条提示词模板，支持参数占位符 {param}，绑定到角色。
与内置 SKILLS（可执行工具链）区分：custom skill = "智能体提示词 + 角色可见"。
存储在 data/custom_skills.json，离线可用。
"""
import datetime as _dt
import json
import uuid
from pathlib import Path

import config as C
from src.roles import ROLES, DEFAULT_ROLE

CUSTOM_SKILLS_PATH = C.DATA_DIR / "custom_skills.json"

CUSTOM_SKILL_SCHEMA = {
    "id": str,           # 形如 "c_xxxxx"（系统生成）或用户自定义
    "name": str,         # 显示名
    "description": str,  # 一句话说明
    "prompt": str,       # 提示词模板（可用 {param} 占位符）
    "keywords": list,    # 关键词列表，用于意图匹配
    "roles": list,       # 可见角色 id 列表（空数组=全部角色可见）
    "category": str,     # 分类：自定义
    "params": list,      # [{"key": "...", "label": "...", "unit": "", "required": bool}]
    "created_at": str,
    "updated_at": str,
}


def _load_custom_skills():
    if not CUSTOM_SKILLS_PATH.exists():
        return []
    try:
        with open(CUSTOM_SKILLS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        return [s for s in data if isinstance(s, dict) and s.get("id")]
    except (json.JSONDecodeError, OSError):
        return []


def _save_custom_skills(skills):
    CUSTOM_SKILLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CUSTOM_SKILLS_PATH, "w", encoding="utf-8") as f:
        json.dump(skills, f, ensure_ascii=False, indent=2)


def _validate_custom_skill(data, partial=False):
    """校验自定义技能字段，返回 (ok, cleaned_or_errors, new_id_or_None)"""
    errors = []
    cleaned = {}
    if not partial:
        if not (data.get("name") or "").strip():
            errors.append("技能名称不能为空")
        if not (data.get("prompt") or "").strip():
            errors.append("提示词模板不能为空")
    else:
        if "name" in data and not data.get("name", "").strip():
            errors.append("技能名称不能为空")
        if "prompt" in data and not data.get("prompt", "").strip():
            errors.append("提示词模板不能为空")

    if errors:
        return False, {"errors": errors}, None

    new_id = None
    existing_ids = {s["id"] for s in _load_custom_skills()}
    if "id" not in data or not data.get("id"):
        new_id = "c_" + uuid.uuid4().hex[:8]
        while new_id in existing_ids:
            new_id = "c_" + uuid.uuid4().hex[:8]

    cleaned["id"] = data.get("id") or new_id
    cleaned["name"] = (data.get("name") or "").strip()[:60]
    cleaned["description"] = (data.get("description") or "").strip()[:200]
    cleaned["prompt"] = (data.get("prompt") or "").strip()[:4000]
    cleaned["keywords"] = [k.strip() for k in (data.get("keywords") or []) if k.strip()][:20]
    # 角色绑定：空数组 → 全部角色可见
    roles = data.get("roles") if "roles" in data else []
    if isinstance(roles, list):
        cleaned["roles"] = [r for r in roles if r in ROLES]
    else:
        cleaned["roles"] = []
    cleaned["category"] = (data.get("category") or "自定义").strip()[:20] or "自定义"
    params = data.get("params") or []
    try:
        cleaned["params"] = [
            {
                "key": (p.get("key") or "").strip()[:32],
                "label": (p.get("label") or (p.get("key") or "")).strip()[:32],
                "unit": (p.get("unit") or "").strip()[:16],
                "required": bool(p.get("required", False)),
            }
            for p in params
            if isinstance(p, dict) and (p.get("key") or "").strip()
        ][:10]
    except Exception:
        cleaned["params"] = []
    return True, cleaned, new_id


def list_custom_skills():
    """列出全部自定义技能"""
    return _load_custom_skills()


def get_custom_skill(skill_id):
    for s in _load_custom_skills():
        if s["id"] == skill_id:
            return s
    return None


def create_custom_skill(data):
    ok, cleaned, new_id = _validate_custom_skill(data, partial=False)
    if not ok:
        return None, cleaned["errors"]
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    cleaned["created_at"] = now
    cleaned["updated_at"] = now
    skills = _load_custom_skills()
    if cleaned["id"] in {s["id"] for s in skills}:
        return None, ["技能 ID 冲突，请重新提交"]
    skills.append(cleaned)
    _save_custom_skills(skills)
    return cleaned, None


def update_custom_skill(skill_id, data):
    """更新自定义技能。data 为部分字段字典。"""
    skills = _load_custom_skills()
    idx = None
    for i, s in enumerate(skills):
        if s["id"] == skill_id:
            idx = i
            break
    if idx is None:
        return None, ["技能不存在"]
    ok, cleaned, _ = _validate_custom_skill(data, partial=True)
    if not ok:
        return None, cleaned["errors"]
    merged = dict(skills[idx])
    merged.update(cleaned)
    merged["id"] = skill_id  # 不允许改 id
    merged["updated_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    skills[idx] = merged
    _save_custom_skills(skills)
    return merged, None


def delete_custom_skill(skill_id):
    skills = _load_custom_skills()
    kept = [s for s in skills if s["id"] != skill_id]
    if len(kept) == len(skills):
        return False, "技能不存在"
    _save_custom_skills(kept)
    return True, None


def merge_skills_for_role(role_id, skills_registry=None):
    """内置技能 ∪ 该角色可见的自定义技能（按 modules 与 roles 过滤）

    Args:
        role_id: 角色 id
        skills_registry: 内置 SKILLS 列表；None 时延迟从 src.agent 导入（避免循环依赖）
    """
    role = ROLES.get(role_id) or ROLES[DEFAULT_ROLE]
    visible_modules = role["modules"]
    if skills_registry is None:
        # 延迟 import 避免与 src.agent 循环依赖
        from src.agent import SKILLS as skills_registry  # noqa: PLC0415
    builtin = [
        {k: v for k, v in s.items() if k != "strong_keywords"}
        for s in skills_registry
        if s.get("module_id") in visible_modules
    ]
    custom = [
        {
            "id": s["id"],
            "name": s["name"],
            "category": s.get("category") or "自定义",
            "description": s.get("description") or "",
            "prompt": s.get("prompt") or "",
            "keywords": s.get("keywords", []),
            "params": s.get("params", []),
            "roles": s.get("roles", []),
            "builtin": False,
            "module_id": "custom",
            "module_title": "技能库",
            "source": "用户自定义技能",
            "created_at": s.get("created_at"),
            "updated_at": s.get("updated_at"),
        }
        for s in _load_custom_skills()
        if not s.get("roles") or role_id in s.get("roles", [])
    ]
    return builtin + custom
