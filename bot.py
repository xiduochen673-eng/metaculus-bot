"""Forecasts open tournament questions and posts each forecast with a private comment.

  python bot.py --loop-minutes 40      normal use: look for new questions, forecast, look again
  python bot.py --test                 forecasts the unscored bot testing area
  python bot.py --check                checks the logins and posts nothing

The log stays short on purpose: in a public repository anyone can read it, so it never shows a forecast.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import distributions as dist
import metaculus_api as api
import models
import prompts
import series

CFG = json.loads((pathlib.Path(__file__).parent / "config.json").read_text())


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(text) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def minutes_left(q: dict) -> float:
    close = parse_time(q.get("scheduled_close_time"))
    return 1e9 if close is None else (close - now_utc()).total_seconds() / 60


def fmt(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-6 else f"{x:.6g}"


class Plan:
    """What is asked about one question, and how an answer becomes a forecast."""

    def __init__(self, q: dict):
        self.q, self.kind = q, q["type"]
        self.scale = self.bins = None
        self.bounds = ""
        if self.kind in ("numeric", "discrete", "date"):
            self.scale = dist.Scale(q["scaling"], q.get("open_lower_bound"), q.get("open_upper_bound"),
                                    self.kind == "discrete")
            if self.kind == "discrete" and self.scale.bins <= 45:
                self.bins = [fmt(v) for v in self.scale.bin_values()]
            self.bounds = self._bounds()

    def _bounds(self) -> str:
        s = self.scale
        show = (lambda v: datetime.fromtimestamp(v, timezone.utc).date().isoformat()) if self.kind == "date" else fmt
        lo, hi = (self.bins[0], self.bins[-1]) if self.bins else (show(s.lo), show(s.hi))
        low = (f"An outcome below {lo} is possible" + ("; put its chance in below_range." if self.bins else "; go below it if you believe so.")
               if s.open_lower else f"The outcome cannot be below {lo}.")
        high = (f"An outcome above {hi} is possible" + ("; put its chance in above_range." if self.bins else "; go above it if you believe so.")
                if s.open_upper else f"The outcome cannot be above {hi}.")
        return f"{low} {high}"

    def read(self, a: dict):
        """One model's answer as a forecast. Raises if the answer can't be used."""
        if self.kind == "binary":
            p = float(a["probability_yes"])
            if not 0 <= p <= 100:
                raise ValueError("probability out of range")
            return p / 100
        if self.kind == "multiple_choice":
            return self._options(a["options"])
        if self.bins:
            return self._values(a)
        pts = {}
        for row in a["percentiles"]:
            v = row["value"]
            if self.kind == "date":
                v = datetime.fromisoformat(str(v)[:10]).replace(tzinfo=timezone.utc).timestamp()
            pts[float(row["percentile"])] = float(v)
        cdf = dist.percentiles_to_cdf(pts, self.scale, CFG["tail_weight"], CFG["tail_stretch"])
        dist.check_cdf(cdf, self.scale)
        return cdf

    def _options(self, rows: list[dict]) -> dict[str, float]:
        given = {str(r["name"]).strip().casefold(): max(0.0, float(r["probability"])) for r in rows}
        names = self.q["options"]
        got = {o: given.get(o.strip().casefold()) for o in names}
        missing = [o for o, v in got.items() if v is None]
        if len(missing) > max(1, len(names) // 4):
            raise ValueError("options don't match")
        got = {o: (0.0 if v is None else v) for o, v in got.items()}
        total = sum(got.values())
        if total <= 0:
            raise ValueError("options are all zero")
        return {o: v / total for o, v in got.items()}

    def _values(self, a: dict) -> list[float]:
        given = {}
        for r in a["values"]:
            try:
                given[fmt(float(str(r["value"]).replace(",", "").lstrip("+")))] = max(0.0, float(r["probability"]))
            except ValueError:
                continue
        if not set(given) & set(self.bins):
            raise ValueError("values don't match")
        cdf = dist.pmf_to_cdf([given.get(b, 0.0) for b in self.bins], a.get("below_range") or 0,
                              a.get("above_range") or 0, self.scale)
        dist.check_cdf(cdf, self.scale)
        return cdf

    def combine(self, runs: list):
        if self.kind == "binary":
            return round(dist.combine_binary(runs), 4)
        if self.kind == "multiple_choice":
            return dist.combine_options(runs, self.q["options"])
        cdf = dist.average_cdfs(runs, self.scale)
        dist.check_cdf(cdf, self.scale)
        return cdf

    def describe(self, f) -> str:
        if self.kind == "binary":
            return f"{100 * f:.1f}% yes"
        if self.kind == "multiple_choice":
            return ", ".join(f"{o}: {100 * p:.1f}%" for o, p in f.items())
        out, n = [], len(f) - 1
        for p in (0.1, 0.25, 0.5, 0.75, 0.9):
            i = next((i for i, c in enumerate(f) if c >= p), n)
            if i == 0 or f[i] < p:
                out.append(f"p{int(p * 100)} outside the range")
                continue
            loc = (i - 1 + (p - f[i - 1]) / (f[i] - f[i - 1])) / n
            v = self.scale.to_value(loc)
            out.append(f"p{int(p * 100)}=" + (datetime.fromtimestamp(v, timezone.utc).date().isoformat()
                                              if self.kind == "date" else f"{v:.6g}"))
        return ", ".join(out)


class Wait(Exception):
    """Nothing is wrong: Claude can't be used right now, and there is still time to try again."""


def forecast(q: dict, t: dict, runs: int) -> tuple[object, str, int]:
    plan = Plan(q)
    now = now_utc()
    note = series.note_for(q, now) if plan.scale is not None else ""
    stamp = now.strftime("%Y-%m-%d %H:%M")
    cfg = {**CFG["claude"], **t.get("claude", {})}
    asks = [prompts.build(q, i, stamp, note, plan.bins, plan.bounds, runs, cfg.get("max_lookups", 0)) for i in range(runs)]
    done: list[tuple[str, dict, object]] = []
    problems: list[str] = []

    def one(name, fn, prompt, schema, cfg):
        answer = fn(prompt, schema, cfg)
        return name, answer, plan.read(answer)

    def collect(jobs):
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
            for f in as_completed([pool.submit(one, *j) for j in jobs]):
                try:
                    done.append(f.result())
                except Exception as e:                        # noqa: BLE001  one bad run never stops the rest
                    problems.append(f"{type(e).__name__}: {str(e)[:220]}")

    why = ""
    if models.has_claude():
        why = models.USAGE.why_not(t.get("week_budget_usd", CFG["week_budget_usd"]))
        if not why:
            collect([(f"Claude {i + 1}", models.ask_claude, p, s, cfg) for i, (p, s) in enumerate(asks)])
            why = "" if done else models.USAGE.why_not(1e9)
    if not done and os.environ.get("OPENROUTER_API_KEY"):
        p, s = asks[0]
        collect([("OpenRouter", models.ask_openrouter, p, s, CFG["openrouter"])])
    if os.environ.get("GEMINI_API_KEY"):
        briefs = [str(a.get("research_brief", ""))[:6000] for _, a, _ in done]
        # Without research it is only worth asking about a number whose history is known, and only as a last chance.
        if briefs or (note and minutes_left(q) < CFG["last_chance_minutes"]):
            collect([("Gemini", models.ask_gemini, prompts.second_opinion(q, stamp, note, briefs or ["(none this time)"], asks[0][0]),
                      asks[0][1], CFG["gemini"])])
    if not done:
        if why:
            raise Wait(why)
        raise models.ModelError("; ".join(problems) or "no model is set up")
    votes = [f for _, _, f in done]
    if len(done) == 2 and done[1][0] == "Gemini":             # the model that did the research counts double
        votes = [votes[0], votes[0], votes[1]]
    final = plan.combine(votes)
    text = [f"Forecast: {plan.describe(final)}", f"Combined from {len(done)} independent run(s)."]
    for name, a, f in done:
        text.append(f"\n## {name}: {plan.describe(f)}\n{str(a.get('reasoning', ''))[:2500]}"
                    f"\n\nResearch:\n{str(a.get('research_brief', ''))[:3500]}")
    return final, "\n".join(text)[:14000], len(done)


def tournament_id(t: dict) -> str:
    """Quarterly tournaments are written as market-pulse-{yy}q{q}."""
    d = now_utc()
    return t["id"].format(yy=f"{d.year % 100:02d}", q=(d.month - 1) // 3 + 1)


def stage(q: dict, t: dict, redo: bool) -> str | None:
    """"first", "last" or None.
    only_last_hours: wait until that many hours before the close, where only the forecast at the close counts.
    refresh_hours: forecast once early on as well, and again in the last hours."""
    if q.get("status", "open") != "open":
        return None
    when = api.last_forecast(q)
    hours = t.get("only_last_hours") or t.get("refresh_hours") or 0
    final_hours = hours and minutes_left(q) < 60 * hours
    if when is None or redo:
        if t.get("only_last_hours") and not final_hours:
            return None
        return "last" if final_hours or not hours else "first"
    if final_hours and when < parse_time(q["scheduled_close_time"]).timestamp() - 3600 * hours:
        return "last"
    return None


def work_on(post_id: int, question_id: int, t: dict, redo: bool) -> bool:
    """True when a forecast was posted, False when there was nothing to do."""
    q = next((x for x in api.questions_in(api.post_details(post_id)) if x["id"] == question_id), None)
    step = q and stage(q, t, redo)
    if not step:
        return False
    left = minutes_left(q)
    if left < CFG["min_minutes_left"]:
        print(f"question {question_id}: closes too soon, skipped")
        return False
    start = time.time()
    final, text, n = forecast(q, t, t["runs"] if step == "last" and left > 25 else 1)
    if minutes_left(q) < 0.3:
        print(f"question {question_id}: closed while forecasting")
        return False
    api.submit(q["id"], q["type"], final)
    api.comment(post_id, f"{q['title']}\n{text}")
    print(f"question {question_id}: {q['type']} forecast posted from {n} run(s) in {time.time() - start:.0f}s")
    return True


def sweep(tournaments: list[dict], seen: set, redo: bool) -> tuple[int, int]:
    todo = []
    for t in tournaments:
        try:
            for post in api.open_posts(tournament_id(t)):
                for q in api.questions_in(post):
                    step = stage(q, t, redo)
                    if step and (q["id"], step) not in seen:
                        todo.append((minutes_left(q), q["id"], post["id"], step, t))
        except RuntimeError as e:
            print(f"{t['label']}: {e}")
    todo = sorted(todo, key=lambda x: x[:2])[:CFG["max_questions_per_run"]]
    ok = bad = 0
    waiting: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=CFG["parallel_questions"]) as pool:
        jobs = {pool.submit(work_on, pid, qid, t, redo): (qid, step) for _, qid, pid, step, t in todo}
        for f in as_completed(jobs):
            try:
                ok += f.result()
                seen.add(jobs[f])
            except Wait as e:
                waiting[str(e)] = waiting.get(str(e), 0) + 1
            except Exception as e:                            # noqa: BLE001  tried again on the next look
                bad += 1
                print(f"question {jobs[f][0]}: failed, will try again ({type(e).__name__}: {str(e)[:260]})")
    for why, n in waiting.items():
        print(f"{n} question(s) waiting: {why}")
    return ok, bad


def check() -> int:
    good = True
    try:
        me = api.whoami()
        print(f"Metaculus login works: {me.get('username')} (bot account: {me.get('is_bot')})")
        if me.get("is_bot") is False:
            print("  This token belongs to a person, not a bot. Create a bot in Settings > My Forecasting Bots.")
            good = False
    except RuntimeError as e:
        print(f"Metaculus login failed: {e}")
        good = False
    if models.has_claude():
        try:
            schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
            models.ask_claude("Reply with ok = true.", schema, {**CFG["claude"], "effort": "low", "timeout_s": 180})
            models.USAGE.off_until = 0.0                          # it answered, so no limit is in the way
            print("Claude login works")
            if models.USAGE.credits_on:
                print("  Usage credits are ON. Turn them off in claude.ai Settings > Usage, so this can never cost money.")
        except models.ModelError as e:
            print(f"Claude login failed: {e}")
            good = False
    else:
        print("No Claude login set")
        good = good and bool(os.environ.get("OPENROUTER_API_KEY"))
    print("Gemini key:", "set" if os.environ.get("GEMINI_API_KEY") else "not set (optional)")
    print("OpenRouter key:", "set" if os.environ.get("OPENROUTER_API_KEY") else "not set (optional, costs money)")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-minutes", type=float, default=0)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not os.environ.get("METACULUS_TOKEN"):
        print("METACULUS_TOKEN is not set")
        return 1
    models.USAGE.save()
    if a.check:
        return check()
    if a.test:
        ok, bad = sweep([{"id": "bot-testing-area", "label": "testing area", "runs": 1}], set(), True)
        print(f"testing area: {ok} posted, {bad} failed")
        return 1 if bad or not ok else 0
    end, seen, posted, failed = time.time() + 60 * a.loop_minutes, set(), 0, 0
    while True:
        ok, failed = sweep(CFG["tournaments"], seen, False)
        posted += ok
        wait = 60 * CFG["poll_minutes"]
        if time.time() + wait > end:
            break
        time.sleep(wait)
    print(f"done: {posted} posted, {failed} still failing")
    return 1 if failed and not posted else 0


if __name__ == "__main__":
    sys.exit(main())
