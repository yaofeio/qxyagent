# -*- coding: utf-8 -*-
"""草场监测记录存储

与载畜量核算共用同一数据口径：面积、产草量、利用率、植被盖度。
记录写入 data/livestock.db，供「资源与经营 · 草场载畜」直接引用。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config as C


def _conn() -> sqlite3.Connection:
    Path(C.LIVESTOCK_DB).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.LIVESTOCK_DB)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS pasture_records(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                plot TEXT,
                area_ha REAL NOT NULL,
                yield_kg_dm_per_ha REAL NOT NULL,
                utilization REAL,
                coverage REAL,
                note TEXT,
                source TEXT,
                created_at TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS pasture_sensor(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                device_id TEXT,
                plot TEXT,
                soil_moisture REAL,
                soil_temp REAL,
                pasture_height REAL,
                coverage REAL,
                air_temp REAL,
                humidity REAL,
                battery REAL,
                issues TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL
            )
        """)


def add_record(area_ha: float, yield_kg_dm_per_ha: float, ts: Optional[str] = None,
               plot: str = "", utilization: Optional[float] = None,
               coverage: Optional[float] = None, note: str = "",
               source: str = "manual") -> Dict:
    init_db()
    ts = ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO pasture_records(ts, plot, area_ha, yield_kg_dm_per_ha, "
            "utilization, coverage, note, source, created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (ts, plot, float(area_ha), float(yield_kg_dm_per_ha),
             utilization, coverage, note, source,
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        return {"ok": True, "id": cur.lastrowid, "ts": ts}


def list_records(limit: int = 50) -> List[Dict]:
    init_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM pasture_records ORDER BY ts DESC, id DESC LIMIT ?",
            (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def latest_record() -> Optional[Dict]:
    rows = list_records(1)
    return rows[0] if rows else None


def add_sensor(record: Dict, issues: List[str], raw: Optional[Dict] = None) -> Dict:
    """保存清洗后的传感器记录，保留原始报文与清洗说明。"""
    init_db()
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO pasture_sensor(ts, device_id, plot, soil_moisture, soil_temp, "
            "pasture_height, coverage, air_temp, humidity, battery, issues, raw_json, "
            "created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (record.get("ts"), record.get("device_id"), record.get("plot"),
             record.get("soil_moisture"), record.get("soil_temp"),
             record.get("pasture_height"), record.get("coverage"),
             record.get("air_temp"), record.get("humidity"), record.get("battery"),
             json.dumps(issues, ensure_ascii=False),
             json.dumps(raw or {}, ensure_ascii=False),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        return {"ok": True, "id": cur.lastrowid}


def list_sensors(limit: int = 20, plot: Optional[str] = None) -> List[Dict]:
    init_db()
    sql = "SELECT * FROM pasture_sensor"
    params: List = []
    if plot:
        sql += " WHERE plot = ?"
        params.append(plot)
    sql += " ORDER BY ts DESC, id DESC LIMIT ?"
    params.append(int(limit))
    with _conn() as con:
        rows = con.execute(sql, params).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["issues"] = json.loads(d.get("issues") or "[]")
        except (TypeError, ValueError):
            d["issues"] = []
        d.pop("raw_json", None)
        result.append(d)
    return result


def latest_sensor(plot: Optional[str] = None) -> Optional[Dict]:
    rows = list_sensors(1, plot)
    return rows[0] if rows else None
