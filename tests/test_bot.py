"""Runs the whole bot against a pretend Metaculus and a pretend Claude. No network, no cost."""
import json, math, os, pathlib, random, subprocess, sys, threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from fake_answers import answer  # noqa: E402
import distributions as dist  # noqa: E402
import models, series  # noqa: E402

NOW = datetime.now(timezone.utc)


def q(i, kind, minutes=120, **kw):
    base = {"id": 1000 + i, "title": f"Question {i}", "type": kind, "status": "open", "description": "Background.",
            "resolution_criteria": "Resolves per the source.", "fine_print": "",
            "scheduled_close_time": (NOW + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z"),
            "scheduled_resolve_time": (NOW + timedelta(days=20)).isoformat().replace("+00:00", "Z"),
            "my_forecasts": {"latest": None}}
    return {"id": i, "question": {**base, **kw}}


def scaled(lo, hi, zero=None, n=200):
    return {"scaling": {"range_min": lo, "range_max": hi, "zero_point": zero, "inbound_outcome_count": n}}


def sub(i, minutes, ago=None, status="open"):
    """One period of a question group; ago = minutes since this bot last forecast it."""
    x = q(i, "numeric", minutes, open_lower_bound=True, open_upper_bound=True, **scaled(-10, 10))["question"]
    for k in ("description", "resolution_criteria", "fine_print"):
        del x[k]
    done = None if ago is None else {"forecast_values": [.1], "start_time": NOW.timestamp() - 60 * ago}
    return {**x, "title": f"Period {i}", "status": status, "my_forecasts": {"latest": done}}


DAY = NOW.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
POSTS = {
    "spring-futureeval-2027": [
        q(1, "binary"), q(2, "multiple_choice", options=["A, or so", "B", "Other"]),
        q(3, "numeric", description="TESTRANGE 0 500", open_lower_bound=False, open_upper_bound=True, unit="cases", **scaled(0, 500)),
        q(4, "numeric", description="TESTRANGE 10 10000", open_lower_bound=True, open_upper_bound=True, **scaled(10, 10000, zero=0)),
        q(5, "discrete", open_lower_bound=False, open_upper_bound=True, **scaled(-0.5, 10.5, n=11)),
        q(6, "date", description=f"TESTRANGE {DAY} {DAY + 90 * 86400}", open_lower_bound=False, open_upper_bound=True, **scaled(DAY, DAY + 90 * 86400)),
        q(7, "binary", minutes=3),                                                   # closes too soon
        q(8, "binary", my_forecasts={"latest": {"forecast_values": [.4, .6]}}),       # already done
        {"id": 9, "question": None, "group_of_questions": {}},                        # an empty group
    ],
    "minibench": [q(20, "binary")],
    f"market-pulse-{NOW.year % 100:02d}q{(NOW.month - 1) // 3 + 1}": [{
        "id": 40, "title": "How much will A's returns exceed B's?", "group_of_questions": {
            "description": "TESTRANGE -10 10", "resolution_criteria": "Per the source.", "fine_print": "", "questions": [
                sub(41, minutes=5000), sub(42, minutes=300, ago=3000), sub(43, minutes=300, ago=60), sub(44, minutes=400),
                sub(45, minutes=5000, ago=100), sub(46, minutes=9000, status="upcoming")]}}], "bot-testing-area": [q(30, "binary", my_forecasts={"latest": {"forecast_values": [.4, .6]}})],
}


class Site(BaseHTTPRequestHandler):
    got, gemini, fail_once = [], [], set()

    def log_message(self, *a): pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        assert self.headers["Authorization"] == "Token secret-metaculus"
        if u.path == "/api/users/me/":
            return self._send({"username": "test-bot", "is_bot": True})
        if u.path == "/api/posts/":
            if "list" not in Site.fail_once:
                Site.fail_once.add("list")
                return self._send({"detail": "slow down"}, 429)
            return self._send({"results": POSTS.get(parse_qs(u.query)["tournaments"][0], []), "next": None})
        pid = int(u.path.strip("/").split("/")[-1])
        self._send(next(p for ps in POSTS.values() for p in ps if p["id"] == pid))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/gemini/"):
            text = body["contents"][0]["parts"][0]["text"]
            Site.gemini.append(text)
            out = answer(text, json.loads(text.split("this schema:\n")[1]))
            return self._send({"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}]})
        Site.got.append((self.path, body))
        self._send({})


@pytest.fixture()
def site():
    Site.got, Site.gemini, Site.fail_once = [], [], set()
    s = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/api"
    s.shutdown()


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_FILE", str(tmp_path / "state.json"))
    return tmp_path / "state.json"


def run(site, *args, **env):
    e = {**os.environ, "METACULUS_API": site, "METACULUS_TOKEN": "secret-metaculus", "RETRY_BASE": "0.01",
         "CLAUDE_CODE_OAUTH_TOKEN": "secret-claude", "CLAUDE_BIN": str(ROOT / "tests/fake_claude.py"), **env}
    for k in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        if k not in env:
            e.pop(k, None)
    return subprocess.run([sys.executable, str(ROOT / "bot.py"), *args], env=e, capture_output=True, text=True, timeout=120)


def official_ok(cdf, scale):
    """The site's published limits, written out separately from the bot's own check."""
    c = np.array(cdf); d = np.diff(c)
    assert len(c) == scale.bins + 1 and d.min() >= 5e-5 and d.max() <= max(0.2, 0.2 * 200 / scale.bins) + 1e-9
    assert (c[0] >= .001) if scale.open_lower else c[0] == 0
    assert (c[-1] <= .999) if scale.open_upper else c[-1] == 1


def test_whole_run(site):
    p = run(site)
    assert p.returncode == 0, p.stdout + p.stderr
    sent = {b[0]["question"] - 1000: b[0] for path, b in Site.got if path.endswith("/questions/forecast/")}
    notes = {b["on_post"]: b for path, b in Site.got if path.endswith("/comments/create/")}
    assert set(sent) == {1, 2, 3, 4, 5, 6, 20, 42, 44} and set(notes) == {1, 2, 3, 4, 5, 6, 20, 40}
    group = {b["text"].split("\n")[0]: b["text"] for path, b in Site.got if path.endswith("/comments/create/") and b["on_post"] == 40}
    runs = {k.split("Period ")[1].rstrip(")"): v.split("Combined from ")[1][0] for k, v in group.items()}
    assert runs == {"42": "1", "44": "1"} and all(k.startswith("How much will A's") for k in group)
    assert .5 < sent[1]["probability_yes"] < .75 and sent[1]["continuous_cdf"] is None
    mc = sent[2]["probability_yes_per_category"]
    assert list(mc) == ["A, or so", "B", "Other"] and abs(sum(mc.values()) - 1) < 1e-9
    for i in (3, 4, 5, 6):
        item = next(x["question"] for x in POSTS["spring-futureeval-2027"] if x["id"] == i)
        official_ok(sent[i]["continuous_cdf"], dist.Scale(item["scaling"], item["open_lower_bound"], item["open_upper_bound"], item["type"] == "discrete"))
    assert all(n["is_private"] and n["included_forecast"] and "Forecast:" in n["text"] for n in notes.values())
    assert all("1 independent run(s)" in n["text"] for n in notes.values())
    for secret in ("secret-metaculus", "secret-claude", "% yes", "Base rate"):
        assert secret not in p.stdout + p.stderr                                   # the log is public


def test_plain_text_answers_and_flaky_runs(site):
    assert run(site, FAKE_CLAUDE_MODE="text").returncode == 0
    Site.got.clear()
    run(site, FAKE_CLAUDE_MODE="flaky")
    assert any(path.endswith("/questions/forecast/") for path, _ in Site.got)


def test_models_lookups_and_spending_cap(site, tmp_path, own_state):
    log = tmp_path / "calls.jsonl"
    assert run(site, FAKE_CLAUDE_LOG=str(log)).returncode == 0
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    used = [c["args"][c["args"].index("--model") + 1] for c in calls]
    assert used.count("sonnet") == 1 and used.count("opus") == 8                    # the cheaper model only for MiniBench
    assert all("at most 10 searches" in c["prompt"] and "--max-budget-usd" in c["args"] for c in calls)
    assert all(a != b for c in calls for a, b in zip(c["args"], c["args"][1:]))       # never falls back to the same model
    assert abs(json.loads(own_state.read_text())["spent"] - .4 * len(calls)) < 1e-6


def test_usage_limit_posts_nothing_and_waits(site, own_state):
    p = run(site, FAKE_CLAUDE_MODE="limit")
    assert p.returncode == 0 and not Site.got and "limit is used up until" in p.stdout and "failed" not in p.stdout.split("done:")[0]
    Site.got.clear()
    p = run(site)                                                                     # the limit hasn't reset yet
    assert not Site.got and "limit is used up until" in p.stdout
    own_state.write_text(json.dumps({**json.loads(own_state.read_text()), "off_until": 0}))
    run(site)
    assert Site.got


def test_never_spends_usage_credits(site):
    import time
    start = time.time()
    p = run(site, FAKE_CLAUDE_MODE="credits")
    assert not Site.got and time.time() - start < 25
    assert "limit is used up until" in p.stdout or "before spending money" in p.stdout
    assert "Usage credits are ON" in run(site, "--check", FAKE_CLAUDE_MODE="credits-on").stdout
    assert "Usage credits are ON" not in run(site, "--check").stdout


def test_weekly_share(site, own_state):
    week = models.Usage._week()
    own_state.write_text(json.dumps({"week": week, "spent": 7, "off_until": 0}))
    p = run(site)
    sent = {b[0]["question"] - 1000 for path, b in Site.got if path.endswith("/questions/forecast/")}
    assert 20 not in sent and 1 in sent and "this week's share" in p.stdout               # MiniBench waits first
    Site.got.clear()
    own_state.write_text(json.dumps({"week": week, "spent": 16.1, "off_until": 0}))
    assert run(site).returncode == 0 and not Site.got
    own_state.write_text(json.dumps({"week": "2026-W01", "spent": 99, "off_until": 0}))    # a new week starts at zero
    run(site)
    assert Site.got


def test_free_second_vote_counts_half(site):
    p = run(site, GEMINI_API_KEY="secret-gemini", GEMINI_API=site.replace("/api", "/gemini"))
    assert p.returncode == 0 and len(Site.gemini) == 9 and "secret-gemini" not in p.stdout
    notes = {b["on_post"]: b["text"] for path, b in Site.got if path.endswith("/comments/create/")}
    assert "2 independent run(s)" in notes[1] and "## Gemini" in notes[1]
    votes = [float(x.split("%")[0]) for x in notes[1].split(": ")[2:] if x[:2].isdigit()]
    final = float(notes[1].split("Forecast: ")[1].split("%")[0])
    claude, gemini = votes[-2], votes[-1]
    assert min(claude, gemini) - .1 <= final <= max(claude, gemini) + .1 and abs(final - claude) <= abs(final - gemini) + .2
    assert all("Fact (2027-01-01" in g for g in Site.gemini)                              # it gets the research


def test_gemini_alone_only_as_last_chance(monkeypatch):
    monkeypatch.setenv("METACULUS_TOKEN", "x"); monkeypatch.setenv("GEMINI_API_KEY", "x"); monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "x")
    monkeypatch.setenv("CLAUDE_BIN", str(ROOT / "tests/fake_claude.py"))
    import bot
    monkeypatch.setattr(models.USAGE, "off_until", 4e9)
    monkeypatch.setattr(models, "ask_gemini", lambda p, s, c: answer(p, s))
    monkeypatch.setattr(series, "note_for", lambda q, now: "NVDA: p50=1")
    soon = lambda m: (datetime.now(timezone.utc) + timedelta(minutes=m)).isoformat()
    x = q(1, "numeric", description="TESTRANGE 0 500", open_lower_bound=True, open_upper_bound=True, **scaled(0, 500))["question"]
    main = bot.CFG["tournaments"][0]
    with pytest.raises(bot.Wait):
        bot.forecast({**x, "scheduled_close_time": soon(120)}, main, 1)                   # time left: wait for Claude
    f, text, n = bot.forecast({**x, "scheduled_close_time": soon(20)}, main, 1)
    assert n == 1 and "## Gemini" in text and len(f) == 201
    with pytest.raises(bot.Wait):                                                         # no history: better no forecast
        bot.forecast({**q(2, "binary")["question"], "scheduled_close_time": soon(20)}, main, 1)


def test_testing_area_and_check(site):
    assert run(site, "--test").returncode == 0 and Site.got[0][1][0]["question"] == 1030
    c = run(site, "--check")
    assert "Metaculus login works: test-bot" in c.stdout


@pytest.mark.parametrize("seed", range(300))
def test_random_distributions(seed):
    r = random.Random(seed)
    lo, span = r.choice([-50, 0, 1, 1000, 1.7e9]), 10 ** r.uniform(-2, 8)
    zero = lo - span * 10 ** r.uniform(-4, 0) if r.random() < .3 else None
    s = dist.Scale({"range_min": lo, "range_max": lo + span, "zero_point": zero, "inbound_outcome_count": 200}, r.random() < .5, r.random() < .5, False)
    mid, width = lo + span * r.uniform(-.3, 1.3), span * 10 ** r.uniform(-5, .3)
    pts = {p: mid + width * z for p, z in zip([2.5, 10, 25, 50, 75, 90, 97.5], sorted(r.gauss(0, 1) for _ in range(7)))}
    if zero is not None:
        pts = {p: max(v, zero + span * 1e-6 * (i + 1)) for i, (p, v) in enumerate(pts.items())}
    c = dist.percentiles_to_cdf(pts, s)
    dist.check_cdf(c, s); official_ok(c, s)
    official_ok(dist.average_cdfs([c, dist.percentiles_to_cdf({10: lo, 50: lo + span / 2, 90: lo + span}, s)], s), s)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 11, 40])
def test_discrete(n):
    s = dist.Scale({"range_min": -0.5, "range_max": n - 0.5, "zero_point": None, "inbound_outcome_count": n}, False, True, True)
    assert [round(v, 6) for v in s.bin_values()] == list(range(n))
    c = dist.pmf_to_cdf([100 if i == 0 else 0 for i in range(n)], 0, 0, s)
    dist.check_cdf(c, s); official_ok(c, s)
    assert c[1] - c[0] > (.9 if n <= 40 else .19)


def test_log_scale_matches_the_sites_formula():
    s = dist.Scale({"range_min": 10, "range_max": 10000, "zero_point": 0}, True, True, False)
    for v in (10, 55, 1000, 10000):
        assert abs(s.to_value(s.to_location(v)) - v) < 1e-6 * v


def test_median_is_kept():
    s = dist.Scale({"range_min": 0, "range_max": 100}, True, True, False)
    c = dist.percentiles_to_cdf({10: 40, 50: 50, 90: 62}, s)
    assert abs(np.interp(.5, c, np.linspace(0, 100, 201)) - 50) < .6


def test_series_lookup_and_horizon():
    text = "See https://fred.stlouisfed.org/series/DGS10 and https://finance.yahoo.com/quote/%5EGSPC/ or Praxis (NASDAQ: PRAX)."
    assert series.find_series(text) == [("fred", "DGS10"), ("yahoo", "^GSPC"), ("yahoo", "PRAX")]
    days = [NOW - timedelta(days=i) for i in range(900, 0, -1)]
    r = random.Random(1); v = [100.0]
    for _ in days[1:]:
        v.append(v[-1] * math.exp(r.gauss(0, .01)))
    note = series.summarize("TEST", days, v, NOW + timedelta(days=14))
    assert "about 11 observations" in note and "p50=" in note


def test_json_is_found_in_messy_text():
    assert models.extract_json('I think {not json} so:\n{"a": {"b": 1}, "c": 2} done') == {"a": {"b": 1}, "c": 2}


def test_relative_and_highest_notes(monkeypatch):
    days = [NOW - timedelta(days=i) for i in range(900, 0, -1)]
    r = random.Random(2)
    def walk(step, start):
        v = [start]
        for _ in days[1:]: v.append(v[-1] * math.exp(r.gauss(0, step)))
        return v
    data = {"NVDA": walk(.025, 100), "AAPL": walk(.012, 200), "^VIX": walk(.06, 18)}
    monkeypatch.setattr(series, "_yahoo", lambda s, field="close": (days, [v * (1.04 if field == "high" else 1) for v in data[s]]))
    x = {"title": "How much will Nvidia's stock price returns exceed Apple's (Jan 11 - Jan 22)?",
         "resolution_criteria": "https://finance.yahoo.com/quote/NVDA/history and https://finance.yahoo.com/quote/AAPL/history",
         "scheduled_close_time": NOW.isoformat(), "scheduled_resolve_time": (NOW + timedelta(days=14)).isoformat()}
    note = series.note_for(x, NOW)
    assert note.startswith("NVDA return minus AAPL return") and "over 10 trading days" in note and "YAHOO NVDA" in note
    x = {**x, "title": "What will be the maximum intraday value of the VIX?", "resolution_criteria": "https://finance.yahoo.com/quote/%5EVIX/"}
    top = series.note_for(x, NOW).split("\n")[1]
    assert series.note_for(x, NOW).startswith("^VIX: highest") and float(top.split("p50=")[1].split(",")[0]) > data["^VIX"][-1]
