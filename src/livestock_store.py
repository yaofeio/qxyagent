# -*- coding: utf-8 -*-
"""羊只个体档案与时序数据存储
=========================================================

生产链各模块（健康预警、发情配种、生长预测、溯源）共用同一份个体数据底座：

    animals       个体档案（10 项档案字段 + 出生日期/胎次/状态）
    observations  时序观测（10 项体尺 + 体温、活动量、采食量、体况评分）
    events        生产事件（免疫、驱虫、配种、产羔、治疗、转场）

字段口径与「羊只性能测定 · 数据采集」一致：档案 10 项
（牧场名/地址/个体号/免疫耳号/品种/出生地/年度/性别/年龄/被毛颜色），
体尺 10 项（毛辫长 cm、体重 kg、体高/体斜长/胸围/腹围/胸深/胸宽/管围/尻宽 cm）。

SQLite 单文件，无额外依赖；按 animal_id + 时间建立索引，支撑规则引擎的
基线偏离计算与生产追溯。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS animals (
    animal_id   TEXT PRIMARY KEY,
    ear_tag     TEXT,
    breed       TEXT,
    sex         TEXT,
    birth_date  TEXT,
    origin      TEXT,
    parity      INTEGER,
    status      TEXT DEFAULT '在群',
    farm        TEXT,
    address     TEXT,
    birth_place TEXT,
    year        TEXT,
    age         REAL,
    coat_color  TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    animal_id     TEXT NOT NULL,
    ts            TEXT NOT NULL,
    temp          REAL,
    activity      REAL,
    intake        REAL,
    bcs           REAL,
    weight        REAL,
    wool_length   REAL,
    body_height   REAL,
    body_slant    REAL,
    chest_girth   REAL,
    abdomen_girth REAL,
    chest_depth   REAL,
    chest_width   REAL,
    cannon_girth  REAL,
    rump_width    REAL
);
CREATE INDEX IF NOT EXISTS idx_obs_animal ON observations(animal_id, ts DESC);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    animal_id   TEXT NOT NULL,
    ts          TEXT NOT NULL,
    type        TEXT NOT NULL,
    note        TEXT,
    payload     TEXT
);
CREATE INDEX IF NOT EXISTS idx_evt_animal ON events(animal_id, ts DESC);
"""

# 档案字段：与「数据采集」ARCHIVE_COLS 同序同名
ARCHIVE_FIELDS = ("farm", "address", "animal_id", "ear_tag", "breed",
                  "birth_place", "year", "sex", "age", "coat_color")
# 新增库字段（旧库通过 ALTER TABLE 补齐）
_ANIMAL_MIGRATE = {"farm": "TEXT", "address": "TEXT", "birth_place": "TEXT",
                   "year": "TEXT", "age": "REAL", "coat_color": "TEXT"}

# 体尺字段：observations 列名 → 数据采集字段名（单位见采集表单）
MEASURE_FIELDS = {
    "wool_length": "毛辫长(cm)",
    "weight": "体重(kg)",
    "body_height": "体高(cm)",
    "body_slant": "体斜长(cm)",
    "chest_girth": "胸围(cm)",
    "abdomen_girth": "腹围(cm)",
    "chest_depth": "胸深(cm)",
    "chest_width": "胸宽(cm)",
    "cannon_girth": "管围(cm)",
    "rump_width": "尻宽(cm)",
}
PHYSIO_METRICS = ("temp", "activity", "intake", "bcs")
METRICS = PHYSIO_METRICS + tuple(MEASURE_FIELDS)
_OBS_MIGRATE = {k: "REAL" for k in MEASURE_FIELDS}


def _db_path() -> Path:
    p = Path(getattr(C, "LIVESTOCK_DB", C.DATA_DIR / "livestock.db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def _conn():
    """连接上下文：自动提交并关闭，避免句柄长期占用（Windows 下会锁库文件）。"""
    c = _connect()
    try:
        yield c
        c.commit()
    finally:
        c.close()


def _ensure_columns(conn: sqlite3.Connection, table: str, cols: Dict[str, str]) -> None:
    """为旧库补齐新增列（SQLite 的 ADD COLUMN 幂等处理）。"""
    have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    for name, typ in cols.items():
        if name not in have:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(SCHEMA)
        _ensure_columns(conn, "animals", _ANIMAL_MIGRATE)
        _ensure_columns(conn, "observations", _OBS_MIGRATE)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- 个体档案 ----------------
def upsert_animal(animal_id: str, **fields) -> Dict:
    """新增或更新个体档案（仅更新传入的字段）。"""
    init_db()
    now = _now()
    with _conn() as conn:
        row = conn.execute("SELECT animal_id FROM animals WHERE animal_id=?",
                           (animal_id,)).fetchone()
        if row:
            sets = ", ".join(f"{k}=?" for k in fields) or "updated_at=?"
            vals = list(fields.values()) if fields else [now]
            if fields:
                vals.append(now)
                sets += ", updated_at=?"
            conn.execute(f"UPDATE animals SET {sets} WHERE animal_id=?", vals + [animal_id])
        else:
            cols = ["animal_id", "created_at", "updated_at"] + list(fields.keys())
            vals = [animal_id, now, now] + list(fields.values())
            conn.execute(f"INSERT INTO animals({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                         vals)
    return {"ok": True, "animal_id": animal_id}


def get_animal(animal_id: str) -> Optional[Dict]:
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT * FROM animals WHERE animal_id=?", (animal_id,)).fetchone()
    return dict(row) if row else None


def list_animals(limit: int = 200, offset: int = 0, as_dict: bool = False):
    """分页返回个体档案。

    Args:
        limit: 最大返回条数（1-1000）。
        offset: 跳过前 N 条。
        as_dict: True 时返回 {"items": [...], "total": N, "offset": n, "limit": n}
                 （前端分页友好）；False 时直接返回 items 列表（默认，保持向后兼容）。
    """
    init_db()
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    with _conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM animals").fetchone()[0]
        rows = conn.execute(
            "SELECT * FROM animals ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (limit, offset)).fetchall()
    items = [dict(r) for r in rows]
    if as_dict:
        return {"items": items, "total": int(total),
                "offset": offset, "limit": limit}
    return items


def age_days(animal: Dict) -> Optional[int]:
    """按出生日期计算日龄。"""
    b = (animal or {}).get("birth_date")
    if not b:
        return None
    try:
        return (date.today() - datetime.strptime(b[:10], "%Y-%m-%d").date()).days
    except ValueError:
        return None


# ---------------- 时序观测 ----------------
def add_observation(animal_id: str, ts: Optional[str] = None, **metrics) -> Dict:
    """写入一条时序观测。metrics 接受生理指标与 10 项体尺（见 METRICS）。"""
    init_db()
    clean = {k: float(v) for k, v in metrics.items() if k in METRICS and v is not None}
    if not clean:
        return {"ok": False, "error": "未提供有效观测指标"}
    cols = ["animal_id", "ts"] + list(clean)
    vals = [animal_id, ts or _now()] + [clean[k] for k in clean]
    with _conn() as conn:
        conn.execute(
            f"INSERT INTO observations({','.join(cols)}) "
            f"VALUES({','.join('?' * len(cols))})", vals)
        oid = conn.execute("SELECT last_insert_rowid() id").fetchone()["id"]
    return {"ok": True, "id": oid, "animal_id": animal_id}


def series(animal_id: str, metric: str = "weight", limit: int = 200) -> List[Dict]:
    """取某指标的时间序列（按时间升序），用于基线与曲线拟合。"""
    if metric not in METRICS:
        return []
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            f"SELECT ts, {metric} AS value FROM observations "
            f"WHERE animal_id=? AND {metric} IS NOT NULL ORDER BY ts DESC LIMIT ?",
            (animal_id, int(limit))).fetchall()
    return [{"ts": r["ts"], "value": r["value"]} for r in reversed(rows)]


def latest_observations(animal_id: str, days: int = 14) -> List[Dict]:
    """取最近若干天的全部观测，供健康规则使用。"""
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM observations WHERE animal_id=? ORDER BY ts DESC LIMIT ?",
            (animal_id, int(days) * 24)).fetchall()
    return [dict(r) for r in rows]


# ---------------- 生产事件 ----------------
def add_event(animal_id: str, type: str, note: str = "", ts: Optional[str] = None,
              payload: Optional[Dict] = None) -> Dict:
    init_db()
    with _conn() as conn:
        conn.execute("INSERT INTO events(animal_id, ts, type, note, payload) VALUES(?,?,?,?,?)",
                     (animal_id, ts or _now(), type, note,
                      json.dumps(payload or {}, ensure_ascii=False)))
    return {"ok": True}


def events(animal_id: str, limit: int = 100) -> List[Dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE animal_id=? ORDER BY ts DESC LIMIT ?",
            (animal_id, int(limit))).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d.get("payload") or "{}")
        except json.JSONDecodeError:
            d["payload"] = {}
        out.append(d)
    return out
