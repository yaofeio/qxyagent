# -*- coding: utf-8 -*-
"""羊只销售台账与市场行情缓存（SQLite）。

与生产链共用 livestock.db 的个体档案；本库只保存销售记录和
国家统计局市场数据的本地缓存，避免重复建设基础数据。
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS sales_records (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    sale_no        TEXT NOT NULL DEFAULT '',
    sale_date      TEXT NOT NULL,
    animal_id      TEXT NOT NULL DEFAULT '',
    ear_tag        TEXT NOT NULL DEFAULT '',
    batch_no       TEXT NOT NULL DEFAULT '',
    heads          INTEGER NOT NULL DEFAULT 1,
    weight_kg      REAL,
    unit_price     REAL,
    amount         REAL,
    buyer          TEXT NOT NULL DEFAULT '',
    destination    TEXT NOT NULL DEFAULT '',
    region         TEXT NOT NULL DEFAULT '',
    channel        TEXT NOT NULL DEFAULT '批发',
    operator       TEXT NOT NULL DEFAULT '',
    note           TEXT NOT NULL DEFAULT '',
    source         TEXT NOT NULL DEFAULT 'manual',
    trace_event_id INTEGER,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sales_date ON sales_records(sale_date DESC, id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS uq_sales_trace
    ON sales_records(trace_event_id) WHERE trace_event_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS market_series (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator    TEXT NOT NULL,
    label        TEXT NOT NULL,
    frequency    TEXT NOT NULL,
    period       TEXT NOT NULL,
    region       TEXT NOT NULL DEFAULT '全国',
    value        REAL NOT NULL,
    unit         TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL DEFAULT '',
    source_url   TEXT NOT NULL DEFAULT '',
    updated_at   TEXT NOT NULL,
    UNIQUE(indicator, frequency, period, region)
);
CREATE INDEX IF NOT EXISTS idx_market_freq ON market_series(frequency, indicator);
CREATE TABLE IF NOT EXISTS sales_sync_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    action  TEXT NOT NULL,
    ok      INTEGER NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    rows    INTEGER NOT NULL DEFAULT 0
);
"""

CHANNELS = ("批发", "零售", "餐饮", "电商", "集团采购", "其他")
FREQUENCIES = ("monthly", "quarterly", "annual")


def _db_path() -> Path:
    p = Path(getattr(C, "SALES_DB", C.DATA_DIR / "sales.db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def _conn():
    c = _connect()
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(SCHEMA)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _num(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _date(value) -> str:
    raw = str(value or "").strip()
    if not raw:
        return datetime.now().strftime("%Y-%m-%d")
    raw = raw.replace("/", "-").replace("T", " ")
    try:
        return datetime.fromisoformat(raw).strftime("%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("销售日期格式应为 YYYY-MM-DD") from exc


def add_record(data: Dict, source: str = "manual",
               trace_event_id: Optional[int] = None) -> Dict:
    """新增一条销售记录；关联个体时自动补耳标、体重并同步在群状态。"""
    if not isinstance(data, dict):
        raise ValueError("销售记录必须是 JSON 对象")
    init_db()
    from src import livestock_store as LS

    sale_date = _date(data.get("sale_date") or data.get("date"))
    animal_id = str(data.get("animal_id") or "").strip()
    animal = LS.get_animal(animal_id) if animal_id else None
    if animal_id and not animal:
        raise ValueError(f"个体 {animal_id} 不存在，请先在档案录入中建档")

    heads = int(_num(data.get("heads")) or (1 if animal_id else 1))
    if heads <= 0 or heads > 100000:
        raise ValueError("销售头数需在 1～100000 之间")
    weight = _num(data.get("weight_kg"))
    if weight is None and animal:
        ws = LS.series(animal_id, "weight", limit=1)
        weight = round(float(ws[-1]["value"]), 1) if ws else None
    unit_price = _num(data.get("unit_price"))
    amount = _num(data.get("amount"))
    if amount is None and weight and unit_price:
        amount = round(weight * unit_price, 2)
    if unit_price is None and amount and weight:
        unit_price = round(amount / weight, 2)
    if weight is not None and (weight <= 0 or weight > 100000):
        raise ValueError("销售重量需大于 0")

    destination = str(data.get("destination") or "").strip()[:80]
    region = str(data.get("region") or "").strip()[:40] or destination or "本地"
    channel = str(data.get("channel") or "批发").strip()
    if channel not in CHANNELS:
        channel = "其他"
    record = {
        "sale_date": sale_date, "animal_id": animal_id,
        "ear_tag": str(data.get("ear_tag") or (animal or {}).get("ear_tag") or "").strip(),
        "batch_no": str(data.get("batch_no") or "").strip()[:80],
        "heads": heads, "weight_kg": weight, "unit_price": unit_price, "amount": amount,
        "buyer": str(data.get("buyer") or "").strip()[:80], "destination": destination,
        "region": region, "channel": channel,
        "operator": str(data.get("operator") or "").strip()[:80],
        "note": str(data.get("note") or "").strip()[:240],
        "source": source, "trace_event_id": trace_event_id,
    }
    cols = list(record)
    now = _now()
    try:
        with _conn() as conn:
            conn.execute(
                f"INSERT INTO sales_records({','.join(cols)},created_at,updated_at) "
                f"VALUES({','.join('?' * len(cols))},?,?)",
                [record[c] for c in cols] + [now, now])
            rid = conn.execute("SELECT last_insert_rowid() id").fetchone()["id"]
            conn.execute("UPDATE sales_records SET sale_no=? WHERE id=?",
                         (f"XS{sale_date.replace('-', '')}-{rid:05d}", rid))
    except sqlite3.IntegrityError as exc:
        raise ValueError("该溯源销售事件已同步过，请勿重复导入") from exc
    if animal_id and str((animal or {}).get("status") or "") != "已销售":
        LS.upsert_animal(animal_id, status="已销售")
    return {"ok": True, "record": get_record(rid)}


def get_record(rid: int) -> Optional[Dict]:
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT * FROM sales_records WHERE id=?", (int(rid),)).fetchone()
    return dict(row) if row else None


def list_records(year: Optional[str] = None, channel: Optional[str] = None,
                 region: Optional[str] = None, q: Optional[str] = None,
                 limit: int = 500) -> List[Dict]:
    init_db()
    where, args = [], []
    if year:
        where.append("sale_date LIKE ?")
        args.append(f"{str(year)[:4]}%")
    if channel:
        where.append("channel=?")
        args.append(channel)
    if region:
        where.append("region=?")
        args.append(region)
    if q:
        where.append("(animal_id LIKE ? OR ear_tag LIKE ? OR batch_no LIKE ? "
                     "OR buyer LIKE ? OR destination LIKE ?)")
        args.extend([f"%{q}%"] * 5)
    sql = "SELECT * FROM sales_records"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY sale_date DESC, id DESC LIMIT ?"
    args.append(int(limit))
    with _conn() as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]


def delete_record(rid: int) -> Dict:
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT * FROM sales_records WHERE id=?", (int(rid),)).fetchone()
        if not row:
            return {"ok": False, "error": "记录不存在"}
        conn.execute("DELETE FROM sales_records WHERE id=?", (int(rid),))
    return {"ok": True}


def trace_event_ids() -> set:
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT trace_event_id FROM sales_records "
                            "WHERE trace_event_id IS NOT NULL").fetchall()
    return {int(r["trace_event_id"]) for r in rows}


# ---------------- 市场行情缓存 ----------------
def upsert_market(rows: List[Dict]) -> int:
    init_db()
    now = _now()
    count = 0
    with _conn() as conn:
        for row in rows:
            conn.execute(
                "INSERT INTO market_series(indicator,label,frequency,period,region,value,"
                "unit,source,source_url,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(indicator,frequency,period,region) DO UPDATE SET "
                "label=excluded.label, value=excluded.value, unit=excluded.unit, "
                "source=excluded.source, source_url=excluded.source_url, "
                "updated_at=excluded.updated_at",
                (row["indicator"], row["label"], row["frequency"], row["period"],
                 row.get("region") or "全国", float(row["value"]), row.get("unit") or "",
                 row.get("source") or "", row.get("source_url") or "", now))
            count += 1
    return count


def market_empty() -> bool:
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT COUNT(*) n FROM market_series").fetchone()
    return not row["n"]


def list_market(indicator: Optional[str] = None, frequency: Optional[str] = None,
                region: Optional[str] = None, limit: int = 2000) -> List[Dict]:
    init_db()
    where, args = [], []
    if indicator:
        where.append("indicator=?")
        args.append(indicator)
    if frequency:
        where.append("frequency=?")
        args.append(frequency)
    if region:
        where.append("region=?")
        args.append(region)
    sql = "SELECT * FROM market_series"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY frequency, indicator, period LIMIT ?"
    args.append(int(limit))
    with _conn() as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]


def market_meta() -> Dict:
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT COUNT(*) n, MAX(updated_at) updated_at, "
                           "MAX(source) source FROM market_series").fetchone()
    return {"count": row["n"], "updated_at": row["updated_at"],
            "source": row["source"]}


def log_sync(action: str, ok: bool, message: str = "", rows: int = 0) -> None:
    init_db()
    with _conn() as conn:
        conn.execute("INSERT INTO sales_sync_log(ts,action,ok,message,rows) VALUES(?,?,?,?,?)",
                     (_now(), action, 1 if ok else 0, message[:400], int(rows)))


def last_sync(action: str = "") -> Optional[Dict]:
    init_db()
    with _conn() as conn:
        sql = "SELECT * FROM sales_sync_log"
        args = []
        if action:
            sql += " WHERE action=?"
            args.append(action)
        sql += " ORDER BY id DESC LIMIT 1"
        row = conn.execute(sql, args).fetchone()
    return dict(row) if row else None
