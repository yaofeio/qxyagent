# -*- coding: utf-8 -*-
"""全程溯源事件账本。

采用资产事件日志与哈希链结构：每条记录保存前一记录摘要，当前摘要由
业务字段、登记时间和前一摘要共同计算。账本只追加，不提供更新、删除接口。
该机制用于发现数据改动，不等同于区块链或数字签名。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config as C

STAGES = ("birth", "raising", "slaughter", "sale", "table")
GENESIS_HASH = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_code    TEXT NOT NULL,
    animal_id     TEXT NOT NULL,
    stage         TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    event_time    TEXT NOT NULL,
    location      TEXT NOT NULL DEFAULT '',
    operator      TEXT NOT NULL DEFAULT '',
    batch_no      TEXT NOT NULL DEFAULT '',
    details       TEXT NOT NULL DEFAULT '{}',
    source        TEXT NOT NULL DEFAULT 'manual',
    previous_hash TEXT NOT NULL,
    event_hash    TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trace_code ON trace_events(trace_code, id);
CREATE INDEX IF NOT EXISTS idx_trace_animal ON trace_events(animal_id, id);
CREATE INDEX IF NOT EXISTS idx_trace_batch ON trace_events(batch_no, id);
"""


def _db_path() -> Path:
    path = Path(getattr(C, "LIVESTOCK_DB", C.DATA_DIR / "livestock.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    conn = _connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _canonical(event: Dict) -> str:
    body = {
        "trace_code": event.get("trace_code", ""),
        "animal_id": event.get("animal_id", ""),
        "stage": event.get("stage", ""),
        "event_type": event.get("event_type", ""),
        "event_time": event.get("event_time", ""),
        "location": event.get("location", ""),
        "operator": event.get("operator", ""),
        "batch_no": event.get("batch_no", ""),
        "details": event.get("details") or {},
        "source": event.get("source", "manual"),
        "created_at": event.get("created_at", ""),
    }
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def calculate_hash(event: Dict) -> str:
    previous = event.get("previous_hash") or GENESIS_HASH
    raw = previous + _canonical(event)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _to_dict(row: sqlite3.Row) -> Dict:
    item = dict(row)
    try:
        item["details"] = json.loads(item.get("details") or "{}")
        if not isinstance(item["details"], dict):
            raise ValueError("details 不是对象")
        item["details_error"] = False
    except (TypeError, ValueError, json.JSONDecodeError):
        item["details"] = {}
        item["details_error"] = True
    return item


def append_event(trace_code: str, animal_id: str, stage: str, event_type: str,
                 event_time: str, location: str = "", operator: str = "",
                 batch_no: str = "", details: Optional[Dict] = None,
                 source: str = "manual") -> Dict:
    """追加事件；同一溯源码在事务内串行接续，避免并发出叉。"""
    if stage not in STAGES:
        raise ValueError("未知溯源环节")
    details = details or {}
    if not isinstance(details, dict):
        raise ValueError("details 必须是对象")
    init_db()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        last = conn.execute(
            "SELECT event_hash FROM trace_events WHERE trace_code=? ORDER BY id DESC LIMIT 1",
            (trace_code,)).fetchone()
        item = {
            "trace_code": trace_code, "animal_id": animal_id, "stage": stage,
            "event_type": event_type, "event_time": event_time,
            "location": location, "operator": operator, "batch_no": batch_no,
            "details": details, "source": source, "created_at": created_at,
            "previous_hash": last["event_hash"] if last else GENESIS_HASH,
        }
        item["event_hash"] = calculate_hash(item)
        cur = conn.execute(
            "INSERT INTO trace_events(trace_code, animal_id, stage, event_type, event_time, "
            "location, operator, batch_no, details, source, previous_hash, event_hash, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (trace_code, animal_id, stage, event_type, event_time, location, operator,
             batch_no, json.dumps(details, ensure_ascii=False, sort_keys=True), source,
             item["previous_hash"], item["event_hash"], created_at))
        item["id"] = cur.lastrowid
        conn.commit()
        item["details_error"] = False
        return item
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_events(animal_id: str = "", trace_code: str = "", batch_no: str = "",
                limit: int = 10000, ascending: bool = True) -> List[Dict]:
    init_db()
    clauses, params = [], []
    for column, value in (("animal_id", animal_id), ("trace_code", trace_code),
                          ("batch_no", batch_no)):
        if value:
            clauses.append(f"{column}=?")
            params.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    order = "ASC" if ascending else "DESC"
    params.append(max(1, min(int(limit), 100000)))
    conn = _connect()
    try:
        rows = conn.execute(
            f"SELECT * FROM trace_events{where} ORDER BY id {order} LIMIT ?", params).fetchall()
    finally:
        conn.close()
    return [_to_dict(r) for r in rows]


def code_for_animal(animal_id: str) -> Optional[str]:
    """返回首次登记的溯源码，避免档案修订导致换码或历史断链。"""
    init_db()
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT trace_code FROM trace_events WHERE animal_id=? ORDER BY id LIMIT 1",
            (animal_id,)).fetchone()
    finally:
        conn.close()
    return row["trace_code"] if row else None


def match(key: str) -> List[Dict]:
    """按溯源码、个体号或批次找到相关个体，不复制档案数据。"""
    init_db()
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT animal_id, trace_code, batch_no FROM trace_events "
            "WHERE trace_code=? OR animal_id=? OR batch_no=? GROUP BY animal_id, trace_code, batch_no",
            (key, key, key)).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def verify(trace_code: str) -> Dict:
    """逐条重算摘要并检查前后链接，返回首个异常位置。"""
    events = list_events(trace_code=trace_code, ascending=True)
    expected_previous = GENESIS_HASH
    errors = []
    for event in events:
        if event.get("details_error"):
            errors.append({"id": event["id"], "error": "details JSON 无法解析"})
        if event.get("previous_hash") != expected_previous:
            errors.append({"id": event["id"], "error": "前序摘要链接不一致"})
        expected_hash = calculate_hash(event)
        if event.get("event_hash") != expected_hash:
            errors.append({"id": event["id"], "error": "事件摘要不一致"})
        expected_previous = event.get("event_hash") or expected_previous
    return {
        "valid": not errors,
        "checked": len(events),
        "errors": errors[:20],
        "algorithm": "SHA-256 前序哈希链",
        "notice": "完整性校验用于发现记录改动，不是区块链或监管数字签名。",
    }
