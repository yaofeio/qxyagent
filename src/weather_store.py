# -*- coding: utf-8 -*-
"""气象观测存储
=========================================================

保存两路观测，支撑"实时气象（墨迹天气）↔ 自建气象站"的交叉校验与追溯：

    source = api      公开 API（网格预报，墨迹读取失败时的回退）
    source = station  自建气象站实测
    source = moji     墨迹天气实时数据（每小时自动读取）

SQLite 单文件，无额外依赖；关键要素单列存储便于比对，原始载荷整体留存便于追溯。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import config as C

VALID_SOURCES = ("api", "station", "moji")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weather_obs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    obs_time    TEXT,
    recorded_at TEXT NOT NULL,
    temp        REAL,
    humidity    REAL,
    pressure    REAL,
    wind_speed  REAL,
    precip      REAL,
    payload     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wobs_source ON weather_obs(source, id DESC);
"""


def _db_path() -> Path:
    p = Path(getattr(C, "WEATHER_DB", C.DATA_DIR / "weather.db"))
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


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(_SCHEMA)


def save(source: str, now: Dict, obs_time: Optional[str] = None) -> int:
    """保存一次观测，返回记录 id。source 取 api/station/moji。"""
    if source not in VALID_SOURCES:
        raise ValueError(f"未知数据源：{source}")
    init_db()
    recorded = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO weather_obs(source, obs_time, recorded_at, temp, humidity, "
            "pressure, wind_speed, precip, payload) VALUES(?,?,?,?,?,?,?,?,?)",
            (source, obs_time or now.get("obs_time") or recorded, recorded,
             now.get("temp"), now.get("humidity"), now.get("pressure"),
             now.get("wind_speed"), now.get("precip"),
             json.dumps(now, ensure_ascii=False)))
        return int(cur.lastrowid)


def latest(source: str) -> Optional[Dict]:
    """取某数据源最近一条观测（含 recorded_at）。"""
    init_db()
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM weather_obs WHERE source=? ORDER BY id DESC LIMIT 1",
            (source,)).fetchone()
    return _row_to_dict(row) if row else None


def history(source: str, limit: int = 50) -> List[Dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM weather_obs WHERE source=? ORDER BY id DESC LIMIT ?",
            (source, int(limit))).fetchall()
    return [_row_to_dict(r) for r in rows]


def purge(days: int = 90) -> int:
    init_db()
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as conn:
        cur = conn.execute("DELETE FROM weather_obs WHERE recorded_at<?", (cutoff,))
        return cur.rowcount


def _row_to_dict(r: sqlite3.Row) -> Dict:
    d = dict(r)
    try:
        d["payload"] = json.loads(d.get("payload") or "{}")
    except json.JSONDecodeError:
        d["payload"] = {}
    return d
