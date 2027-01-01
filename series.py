"""When a question names a FRED series or a stock, fetch its history and work out how far it usually
moves over the time left. Any failure returns an empty note: this is help, never a requirement."""
from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime, timezone

import numpy as np
import requests

UA = {"User-Agent": "Mozilla/5.0 (forecasting bot)"}
QUANTILES = [2.5, 10, 25, 50, 75, 90, 97.5]


def find_series(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for m in re.finditer(r"fred\.stlouisfed\.org/(?:series|graph/\?id=|data)/?([A-Z0-9]{3,20})", text):
        found.append(("fred", m.group(1)))
    for m in re.finditer(r"finance\.yahoo\.com/quote/([A-Za-z0-9.^=%\-]{1,15})", text):
        found.append(("yahoo", m.group(1).replace("%5E", "^").replace("%3D", "=").upper().rstrip(".")))
    for m in re.finditer(r"\((?:NASDAQ|NYSE|NYSE American|AMEX)\s*:\s*([A-Z.]{1,6})\)", text):
        found.append(("yahoo", m.group(1).replace(".", "-")))
    return list(dict.fromkeys(found))[:3]


def _fred(series: str) -> tuple[list[datetime], list[float]]:
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series}, headers=UA, timeout=20)
    r.raise_for_status()
    days, vals = [], []
    for row in list(csv.reader(io.StringIO(r.text)))[1:]:
        try:
            v = float(row[1])
        except (ValueError, IndexError):
            continue
        days.append(datetime.fromisoformat(row[0]).replace(tzinfo=timezone.utc))
        vals.append(v)
    return days, vals


def _yahoo(symbol: str, field: str = "close") -> tuple[list[datetime], list[float]]:
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                     params={"range": "5y", "interval": "1d"}, headers=UA, timeout=20)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    out = [(datetime.fromtimestamp(t, timezone.utc), c)
           for t, c in zip(res["timestamp"], res["indicators"]["quote"][0][field]) if c is not None]
    return [d for d, _ in out], [float(c) for _, c in out]


def summarize(name: str, days: list[datetime], vals: list[float], target: datetime) -> str:
    if len(vals) < 30:
        return ""
    recent = days[-min(len(days), 60):]
    gap = np.median([(b - a).total_seconds() / 86400 for a, b in zip(recent, recent[1:])])
    left = (target - days[-1]).total_seconds() / 86400
    if left <= 0:
        return f"{name}: latest {vals[-1]:g} on {days[-1].date()}."
    steps = max(1, round(left * (5 / 7 if gap < 1.6 else 1 / gap)))
    v = np.array(vals[-1300:])
    if len(v) <= steps + 20:
        return ""
    use_log = bool((v > 0).all()) and gap < 1.6 and v[-1] > 2
    x = np.log(v) if use_log else v
    lines = [f"{name}: latest {vals[-1]:g} on {days[-1].date()}; about {steps} observations until the question resolves."]
    for label, window in (("past year" if gap < 1.6 else "last 24 readings", 252 if gap < 1.6 else 24),
                          ("whole window", len(x))):
        part = x[-(window + steps):]
        move = part[steps:] - part[:-steps]
        if len(move) < 12:
            continue
        move = move - np.median(move) * 0.5                # only half-trust the past trend
        qs = np.percentile(move, QUANTILES)
        lv = [float(vals[-1] * math.exp(q)) if use_log else float(vals[-1] + q) for q in qs]
        lines.append(f"  from {label}: " + ", ".join(f"p{p:g}={a:.6g}" for p, a in zip(QUANTILES, lv)))
    tail = ", ".join(f"{d.date()}: {a:g}" for d, a in list(zip(days, vals))[-8:])
    lines.append(f"  last readings: {tail}")
    return "\n".join(lines)


def trading_days(start: datetime, end: datetime) -> int:
    return max(1, round((end - start).total_seconds() / 86400 * 5 / 7))


def _spread(label: str, moves: np.ndarray, steps: int, unit: str) -> str:
    if len(moves) < 60:
        return ""
    lines = [f"{label}, over {steps} trading days, in {unit}:"]
    for name, part in (("past year", moves[-252:]), ("past 5 years", moves)):
        lines.append(f"  {name}: " + ", ".join(f"p{p:g}={v:.4g}" for p, v in zip(QUANTILES, np.percentile(part, QUANTILES))))
    return "\n".join(lines)


def relative_note(a: str, b: str, steps: int) -> str:
    """How far the return of a usually runs ahead of the return of b."""
    pa, pb = ({d.date(): v for d, v in zip(*_yahoo(s))} for s in (a, b))
    days = sorted(set(pa) & set(pb))
    x, y = (np.array([p[d] for d in days]) for p in (pa, pb))
    return _spread(f"{a} return minus {b} return (turn the sign round for {b} minus {a})",
                   100 * (x[steps:] / x[:-steps] - y[steps:] / y[:-steps]), steps, "percentage points")


def highest_note(symbol: str, steps: int) -> str:
    """How high the highest intraday value usually gets, next to the last close before the period."""
    close, high = ({d.date(): v for d, v in zip(*_yahoo(symbol, f))} for f in ("close", "high"))
    days = sorted(set(close) & set(high))
    c, h = (np.array([p[d] for d in days]) for p in (close, high))
    top = np.array([h[i + 1:i + 1 + steps].max() / c[i] for i in range(len(c) - steps)])
    near = np.abs(np.log(c[:len(top)] / c[-1])) < 0.2                      # days that started from a similar level
    picked = top[near] if near.sum() >= 60 else top
    return _spread(f"{symbol}: highest intraday value in the period, if the last close ({c[-1]:g}) is the level just before it",
                   c[-1] * picked, steps, "index points")


def note_for(q: dict, now: datetime) -> str:
    text = " ".join(str(q.get(k) or "") for k in ("title", "description", "resolution_criteria", "fine_print"))
    try:
        target = datetime.fromisoformat(str(q.get("scheduled_resolve_time")).replace("Z", "+00:00"))
    except ValueError:
        return ""
    try:
        begins = max(now, datetime.fromisoformat(str(q.get("scheduled_close_time")).replace("Z", "+00:00")))
    except ValueError:
        begins = now
    found, notes, title = find_series(text), [], str(q.get("title") or "").lower()
    stocks = [name for source, name in found if source == "yahoo"]
    steps = trading_days(begins, target)
    extra = []
    if len(stocks) == 2 and re.search(r"exceed|outperform|relative|minus", title):
        extra.append(lambda: relative_note(stocks[0], stocks[1], steps))
    if stocks and re.search(r"maximum|highest", title):
        extra.append(lambda: highest_note(stocks[0], steps))

    def plain(source, name):
        return lambda: summarize(f"{source.upper()} {name}", *(_fred if source == "fred" else _yahoo)(name), target)

    for make in extra + [plain(*f) for f in found]:
        try:
            note = make()
            if note:
                notes.append(note)
        except Exception:                                    # noqa: BLE001  history is optional
            continue
    return "\n".join(notes)
