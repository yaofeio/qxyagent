# -*- coding: utf-8 -*-
"""告警中心
=========================================================

统一的告警落库、去重、升级/降级、确认、自动解除与统计。使用 SQLite 单文件
存储，无需额外依赖，便于在笔记本/边缘设备上部署，后续可平滑迁移到
PostgreSQL/TimescaleDB。

告警生命周期
------------
    open（待处理） --ack--> ack（已确认） --resolve--> resolved（已解决）
                                                   └-- 条件消失时自动 resolved

预警分级
--------
与《气象灾害预警信号发布与传播办法》对齐：蓝（Ⅳ级/一般）、黄（Ⅲ级/较重）、
橙（Ⅱ级/严重）、红（Ⅰ级/特别严重）。为兼容历史接口，level 仍保留
info/warning/critical 三档，signal 为对外展示的四色信号。

去重、升级与自动解除
--------------------
· 同一规则（fingerprint）在冷却窗口内不重复新增，只刷新内容与时间；
· 等级升高记 escalated，降低记 deescalated，均写入 alert_events 时间线；
· 气象扫描时可调用 sync_weather_alerts(..., auto_resolve=True)，
  本轮未再命中的规则自动关闭并记录 auto_resolved（预警解除）。
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import config as C

logger = logging.getLogger(__name__)

DEFAULT_COOLDOWN_HOURS = 6.0
LEVEL_ORDER = {"info": 1, "warning": 2, "critical": 3}
LEVEL_TEXT = {"info": "提示", "warning": "警告", "critical": "紧急"}
STATUS_TEXT = {"open": "待处理", "ack": "已确认", "resolved": "已解决"}
ACTION_TEXT = {"created": "产生", "refreshed": "刷新", "escalated": "升级",
               "deescalated": "降级", "ack": "确认", "resolved": "关闭",
               "auto_resolved": "自动解除"}

# 四色预警信号（与 src/weather.py 的 SIGNALS 保持一致）
SIGNAL_META = {
    "blue":   {"name": "蓝色", "grade": "Ⅳ级", "severity": 1, "level": "info"},
    "yellow": {"name": "黄色", "grade": "Ⅲ级", "severity": 2, "level": "warning"},
    "orange": {"name": "橙色", "grade": "Ⅱ级", "severity": 3, "level": "critical"},
    "red":    {"name": "红色", "grade": "Ⅰ级", "severity": 4, "level": "critical"},
}
LEVEL_TO_SIGNAL = {"info": "blue", "warning": "yellow", "critical": "red"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    level       TEXT NOT NULL,
    category    TEXT NOT NULL,
    rule_id     TEXT NOT NULL,
    title       TEXT NOT NULL,
    detail      TEXT NOT NULL,
    advice      TEXT,
    source      TEXT,
    status      TEXT NOT NULL DEFAULT 'open',
    fingerprint TEXT NOT NULL,
    signal      TEXT,
    severity    INTEGER,
    acked_by    TEXT,
    acked_at    TEXT,
    resolved_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_alerts_fp ON alerts(fingerprint);
CREATE TABLE IF NOT EXISTS alert_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id    INTEGER NOT NULL,
    ts          TEXT NOT NULL,
    action      TEXT NOT NULL,
    from_signal TEXT,
    to_signal   TEXT,
    by          TEXT,
    note        TEXT
);
CREATE INDEX IF NOT EXISTS idx_ae_alert ON alert_events(alert_id, id);
"""

_MIGRATE = {"signal": "TEXT", "severity": "INTEGER"}


def _db_path() -> Path:
    p = Path(getattr(C, "ALERT_DB", C.DATA_DIR / "alerts.db"))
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
    """建表并补齐新增列（幂等，可重复调用）。"""
    with _conn() as conn:
        conn.executescript(_SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(alerts)")}
        for name, typ in _MIGRATE.items():
            if name not in have:
                conn.execute(f"ALTER TABLE alerts ADD COLUMN {name} {typ}")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _signal_of(level: str, signal: Optional[str] = None) -> str:
    if signal in SIGNAL_META:
        return signal
    return LEVEL_TO_SIGNAL.get(level, "blue")


def _add_event(conn: sqlite3.Connection, alert_id: int, action: str,
               from_signal: Optional[str] = None, to_signal: Optional[str] = None,
               by: str = "", note: str = "") -> None:
    conn.execute(
        "INSERT INTO alert_events(alert_id, ts, action, from_signal, to_signal, by, note) "
        "VALUES(?,?,?,?,?,?,?)",
        (int(alert_id), _now(), action, from_signal, to_signal, by, note))


def _notify_async(alert: Dict) -> None:
    """可选外发通知：配置环境变量 ALERT_WEBHOOK_URL 后异步 POST。

    通知失败只记录日志，不影响告警落库；未配置时不产生任何网络请求。
    """
    url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if not url:
        return
    body = json.dumps({
        "text": f"[{alert.get('signal_text')}·{alert.get('title')}] {alert.get('detail')}",
        "alert": alert,
    }, ensure_ascii=False).encode("utf-8")

    def _run():
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=3).close()
        except Exception as e:  # noqa: BLE001
            logger.warning("告警外发失败：%s", e)

    threading.Thread(target=_run, daemon=True).start()


def raise_alert(level: str, category: str, rule_id: str, title: str,
                detail: str = "", advice: str = "", source: str = "",
                fingerprint: Optional[str] = None,
                cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
                signal: Optional[str] = None,
                severity: Optional[int] = None) -> Dict:
    """写入一条告警（带冷却去重、等级升级/降级）。

    返回 {"created": True/False, "id": int, "signal": ..., "status": ...}
    created=False 表示命中冷却窗口，已就地刷新原告警。
    """
    if level not in LEVEL_ORDER:
        level = "info"
    signal = _signal_of(level, signal)
    level = SIGNAL_META[signal]["level"]
    severity = int(severity or SIGNAL_META[signal]["severity"])
    fp = fingerprint or f"{category}:{rule_id}"
    now = _now()
    init_db()
    with _conn() as conn:
        since = (datetime.now() - timedelta(hours=cooldown_hours)).strftime("%Y-%m-%d %H:%M:%S")
        row = conn.execute(
            "SELECT * FROM alerts WHERE fingerprint=? AND status!='resolved' "
            "AND updated_at>=? ORDER BY id DESC LIMIT 1", (fp, since)).fetchone()
        if row:
            old_sig = row["signal"] or _signal_of(row["level"])
            old_sev = int(row["severity"] or SIGNAL_META[old_sig]["severity"])
            if severity >= old_sev:
                final_sig, final_sev = signal, severity
            else:
                final_sig, final_sev = old_sig, old_sev
            final_level = SIGNAL_META[final_sig]["level"]
            conn.execute(
                "UPDATE alerts SET updated_at=?, level=?, signal=?, severity=?, title=?, "
                "detail=?, advice=?, source=? WHERE id=?",
                (now, final_level, final_sig, final_sev, title, detail, advice,
                 source, row["id"]))
            if severity > old_sev:
                action = "escalated"
            elif severity < old_sev:
                action = "deescalated"
            else:
                action = "refreshed"
            _add_event(conn, row["id"], action, old_sig, final_sig,
                       note=f"{title}：{detail}")
            return {"created": False, "id": row["id"], "level": final_level,
                    "signal": final_sig, "severity": final_sev,
                    "status": "refreshed", "action": action}
        cur = conn.execute(
            "INSERT INTO alerts(created_at, updated_at, level, category, rule_id, title, "
            "detail, advice, source, status, fingerprint, signal, severity) "
            "VALUES(?,?,?,?,?,?,?,?,?,'open',?,?,?)",
            (now, now, level, category, rule_id, title, detail, advice, source,
             fp, signal, severity))
        aid = int(cur.lastrowid)
        _add_event(conn, aid, "created", None, signal,
                   note=f"{title}：{detail}")
    result = {"created": True, "id": aid, "level": level, "signal": signal,
              "severity": severity, "status": "open"}
    if level != "info":
        result["signal_text"] = SIGNAL_META[signal]["name"]
        _notify_async({**result, "title": title, "detail": detail,
                       "signal_text": SIGNAL_META[signal]["name"]})
    return result


def bulk_raise_from_weather(assessment: Dict, source: str = "气象规则引擎") -> List[Dict]:
    """把 weather.assess() 的风险清单批量写入告警中心（不自动解除）。"""
    results = []
    for r in assessment.get("risks", []):
        results.append(raise_alert(
            level=r["level"], category=r.get("category", "weather"),
            rule_id=r["rule_id"], title=r["title"], detail=r["detail"],
            advice=r.get("advice", ""), source=source,
            signal=r.get("signal"), severity=r.get("severity")))
    return results


def sync_weather_alerts(assessment: Dict, source: str = "气象规则引擎",
                        auto_resolve: bool = False) -> Dict:
    """写入本轮气象风险，并可选地自动解除本轮未再命中的告警。"""
    raised = bulk_raise_from_weather(assessment, source=source)
    resolved: List[int] = []
    if auto_resolve:
        active = {r["rule_id"] for r in assessment.get("risks", [])}
        resolved = auto_resolve_missing(active, category="weather")
    return {"raised": raised, "auto_resolved": resolved,
            "created": sum(1 for r in raised if r.get("created")),
            "escalated": sum(1 for r in raised if r.get("action") == "escalated")}


def auto_resolve_missing(active_rules: set, category: str = "weather",
                         note: str = "风险条件已解除，系统自动关闭") -> List[int]:
    """关闭该类别下、本轮未再命中的未闭环告警（预警解除）。"""
    init_db()
    now = _now()
    resolved: List[int] = []
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, rule_id, detail, signal FROM alerts "
            "WHERE category=? AND status!='resolved'", (category,)).fetchall()
        for r in rows:
            if r["rule_id"] in active_rules:
                continue
            detail = (r["detail"] or "") + "\n" + note
            conn.execute(
                "UPDATE alerts SET status='resolved', resolved_at=?, updated_at=?, detail=? "
                "WHERE id=?", (now, now, detail, r["id"]))
            _add_event(conn, r["id"], "auto_resolved", r["signal"], r["signal"],
                       by="系统", note=note)
            resolved.append(int(r["id"]))
    return resolved


def list_alerts(status: str = "active", level: str = "", category: str = "",
                limit: int = 100, signal: str = "") -> List[Dict]:
    """查询告警。status='active' 表示未解决（open+ack）。"""
    init_db()
    sql = "SELECT * FROM alerts WHERE 1=1"
    args: List = []
    if status == "active":
        sql += " AND status!='resolved'"
    elif status in ("open", "ack", "resolved"):
        sql += " AND status=?"
        args.append(status)
    if level:
        sql += " AND level=?"
        args.append(level)
    if category:
        sql += " AND category=?"
        args.append(category)
    if signal:
        sql += " AND signal=?"
        args.append(signal)
    sql += " ORDER BY CASE level WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, " \
           "severity DESC, updated_at DESC LIMIT ?"
    args.append(int(limit))
    with _conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_alert(alert_id: int) -> Optional[Dict]:
    """单条告警详情（含处置时间线）。"""
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id=?", (int(alert_id),)).fetchone()
        if not row:
            return None
        events = [dict(r) for r in conn.execute(
            "SELECT * FROM alert_events WHERE alert_id=? ORDER BY id", (int(alert_id),))]
    for e in events:
        e["action_text"] = ACTION_TEXT.get(e["action"], e["action"])
    out = _row_to_dict(row)
    out["events"] = events
    return out


def ack_alert(alert_id: int, by: str = "值班员") -> Dict:
    """确认告警（进入处置中）。"""
    init_db()
    now = _now()
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE alerts SET status='ack', acked_by=?, acked_at=?, updated_at=? "
            "WHERE id=? AND status='open'", (by, now, now, int(alert_id)))
        if cur.rowcount:
            row = conn.execute("SELECT signal FROM alerts WHERE id=?",
                               (int(alert_id),)).fetchone()
            _add_event(conn, alert_id, "ack", row["signal"], row["signal"], by=by)
    return {"ok": True, "id": int(alert_id), "status": "ack"}


def resolve_alert(alert_id: int, note: str = "", by: str = "值班员") -> Dict:
    """关闭告警（处置完成）。note 追加到 detail 末尾作为处置记录。"""
    init_db()
    now = _now()
    with _conn() as conn:
        row = conn.execute("SELECT detail, signal FROM alerts WHERE id=?",
                           (int(alert_id),)).fetchone()
        if not row:
            return {"ok": False, "error": "告警不存在"}
        detail = row["detail"] or ""
        if note:
            detail = f"{detail}\n处置记录：{note}"
        conn.execute("UPDATE alerts SET status='resolved', resolved_at=?, updated_at=?, detail=? "
                     "WHERE id=?", (now, now, detail, int(alert_id)))
        _add_event(conn, alert_id, "resolved", row["signal"], row["signal"],
                   by=by, note=note)
    return {"ok": True, "id": int(alert_id), "status": "resolved"}


def stats() -> Dict:
    """告警统计：状态、等级、信号、规则分布、近 7 日趋势与平均处置时长。"""
    init_db()
    with _conn() as conn:
        total = conn.execute("SELECT COUNT(*) c FROM alerts").fetchone()["c"]
        by_status = {r["status"]: r["c"] for r in conn.execute(
            "SELECT status, COUNT(*) c FROM alerts GROUP BY status")}
        active_by_level = {r["level"]: r["c"] for r in conn.execute(
            "SELECT level, COUNT(*) c FROM alerts WHERE status!='resolved' GROUP BY level")}
        active_by_signal = {r["signal"]: r["c"] for r in conn.execute(
            "SELECT COALESCE(signal, 'blue') signal, COUNT(*) c FROM alerts "
            "WHERE status!='resolved' GROUP BY COALESCE(signal, 'blue')")}
        by_rule = [{"rule_id": r["rule_id"], "title": r["title"], "count": r["c"]}
                   for r in conn.execute(
                       "SELECT rule_id, title, COUNT(*) c FROM alerts "
                       "WHERE status!='resolved' GROUP BY rule_id, title "
                       "ORDER BY c DESC LIMIT 5")]
        since24 = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        recent = conn.execute("SELECT COUNT(*) c FROM alerts WHERE created_at>=?",
                              (since24,)).fetchone()["c"]
        auto24 = conn.execute(
            "SELECT COUNT(*) c FROM alert_events WHERE action='auto_resolved' AND ts>=?",
            (since24,)).fetchone()["c"]
        avg_row = conn.execute(
            "SELECT AVG((julianday(resolved_at)-julianday(created_at))*1440) m "
            "FROM alerts WHERE status='resolved' AND resolved_at IS NOT NULL").fetchone()
        avg_minutes = round(avg_row["m"], 1) if avg_row and avg_row["m"] is not None else None
        start = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
        created_rows = {r["d"]: r["c"] for r in conn.execute(
            "SELECT substr(created_at,1,10) d, COUNT(*) c FROM alerts "
            "WHERE substr(created_at,1,10)>=? GROUP BY d", (start,))}
        resolved_rows = {r["d"]: r["c"] for r in conn.execute(
            "SELECT substr(resolved_at,1,10) d, COUNT(*) c FROM alerts "
            "WHERE resolved_at IS NOT NULL AND substr(resolved_at,1,10)>=? GROUP BY d",
            (start,))}
    trend = []
    for i in range(6, -1, -1):
        d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        trend.append({"date": d, "created": created_rows.get(d, 0),
                      "resolved": resolved_rows.get(d, 0)})
    return {
        "total": total,
        "by_status": by_status,
        "active_by_level": active_by_level,
        "active_by_signal": active_by_signal,
        "active_total": sum(active_by_level.values()),
        "last_24h": recent,
        "auto_resolved_24h": auto24,
        "by_rule": by_rule,
        "avg_resolve_minutes": avg_minutes,
        "trend_7d": trend,
    }


def purge_old(days: int = 180) -> int:
    """清理超过保留期的已解决告警，返回删除条数。"""
    init_db()
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as conn:
        conn.execute("DELETE FROM alert_events WHERE alert_id IN "
                     "(SELECT id FROM alerts WHERE status='resolved' AND resolved_at<?)",
                     (cutoff,))
        cur = conn.execute("DELETE FROM alerts WHERE status='resolved' AND resolved_at<?",
                           (cutoff,))
        return cur.rowcount


def _row_to_dict(r: sqlite3.Row) -> Dict:
    d = dict(r)
    sig = d.get("signal") or LEVEL_TO_SIGNAL.get(d.get("level"), "blue")
    meta = SIGNAL_META.get(sig, SIGNAL_META["blue"])
    d["signal"] = sig
    d["severity"] = int(d.get("severity") or meta["severity"])
    d["level_text"] = LEVEL_TEXT.get(d["level"], d["level"])
    d["status_text"] = STATUS_TEXT.get(d["status"], d["status"])
    d["signal_text"] = meta["name"]
    d["grade_text"] = meta["grade"]
    return d
