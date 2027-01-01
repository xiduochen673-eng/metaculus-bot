"""The models that forecast: Claude Code on your own subscription first, then the optional ones."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone

import requests


class ModelError(RuntimeError):
    pass


class Usage:
    """What the bot has used of your plan this week, and whether Claude Code says that a limit is reached.
    Kept in a small file between runs. Amounts are what the same work would cost at API prices; nothing is billed."""

    def __init__(self):
        self.path = os.environ.get("STATE_FILE", "state.json")
        self.lock = threading.Lock()
        self.off_until, self.credits_on, self.week, self.spent = 0.0, None, self._week(), 0.0
        try:
            with open(self.path) as f:
                old = json.load(f)
            self.off_until = float(old.get("off_until") or 0)
            if old.get("week") == self.week:
                self.spent = float(old.get("spent") or 0)
        except (OSError, ValueError):
            pass

    @staticmethod
    def _week() -> str:
        y, w, _ = datetime.now(timezone.utc).isocalendar()
        return f"{y}-W{w:02d}"

    def save(self) -> None:
        with open(self.path, "w") as f:
            json.dump({"week": self.week, "spent": round(self.spent, 3), "off_until": self.off_until}, f)

    def add(self, usd: float) -> None:
        with self.lock:
            if self._week() != self.week:
                self.week, self.spent = self._week(), 0.0
            self.spent += max(0.0, usd)
            self.save()

    def note(self, info: dict) -> None:
        """Takes in one rate_limit_event. Raises at once if the run would be paid for with usage credits."""
        with self.lock:
            if info.get("overageStatus"):
                self.credits_on = info["overageStatus"] != "rejected"
            paying = info.get("isUsingOverage") or info.get("overageInUse") or info.get("rateLimitType") == "overage"
            if paying or info.get("status") == "rejected":
                self.off_until = max(self.off_until, float(info.get("resetsAt") or time.time() + 3600))
                self.save()
        if paying:
            raise ModelError("your plan's limit is used up, and usage credits are on. Stopped before spending money: "
                             "turn usage credits off in claude.ai Settings > Usage")

    def why_not(self, budget: float) -> str:
        """Empty when Claude may be used now."""
        if time.time() < self.off_until:
            return "your Claude limit is used up until " + datetime.fromtimestamp(self.off_until, timezone.utc).strftime("%d %b %H:%M UTC")
        if self._week() == self.week and self.spent >= budget:
            return "this week's share for the bot is used up"
        return ""


USAGE = Usage()


def extract_json(text: str) -> dict:
    """The last complete JSON object in a reply, fenced or bare."""
    for block in reversed(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass
    dec = json.JSONDecoder()
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, end = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (best is None or end > best[1]):
            best = (obj, end)
    if best is None:
        raise ModelError("no JSON answer in the reply")
    return best[0]


def has_claude() -> bool:
    return bool((os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"))
                and shutil.which(os.environ.get("CLAUDE_BIN", "claude")))


def ask_claude(prompt: str, schema: dict, cfg: dict) -> dict:
    """One research-and-forecast session. It may search and open pages and nothing else: no shell and no
    files, so a hostile web page has no way to read this machine's secrets."""
    cmd = [os.environ.get("CLAUDE_BIN", "claude"), "-p", "--output-format", "stream-json", "--verbose",
           "--json-schema", json.dumps(schema), "--model", cfg["model"],
           "--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch,WebFetch",
           "--permission-mode", "dontAsk", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
           "--max-turns", str(cfg.get("max_turns", 40))]
    for key, flag in (("fallback_model", "--fallback-model"), ("effort", "--effort"), ("max_run_usd", "--max-budget-usd")):
        if cfg.get(key) and cfg[key] != cfg["model"]:
            cmd += [flag, str(cfg[key])]
    keep = ("PATH", "HOME", "LANG", "TMPDIR", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
            "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS", "FAKE_CLAUDE_MODE", "FAKE_CLAUDE_LOG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env |= {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    out, late = {}, threading.Event()
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, env=env, cwd=empty)
        timer = threading.Timer(cfg.get("timeout_s", 900), lambda: (late.set(), p.kill()))
        timer.start()
        try:
            try:
                p.stdin.write(prompt)
                p.stdin.close()
            except BrokenPipeError:
                pass
            for line in p.stdout:
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(m, dict):
                    continue
                if m.get("type") == "rate_limit_event":
                    USAGE.note(m.get("rate_limit_info") or {})
                elif m.get("type") == "result":
                    out = m
            p.wait()
        finally:
            timer.cancel()
            if p.poll() is None:
                p.kill()
                p.wait()
            USAGE.add(float(out.get("total_cost_usd") or 0))
    if late.is_set():
        raise ModelError("Claude took too long")
    if not out:
        raise ModelError(f"Claude gave no result (exit {p.returncode})")
    if isinstance(out.get("structured_output"), dict):
        return out["structured_output"]
    if out.get("is_error"):
        raise ModelError("Claude: " + str(out.get("result") or out.get("subtype"))[:160])
    return extract_json(str(out.get("result") or ""))


def ask_gemini(prompt: str, schema: dict, cfg: dict) -> dict:
    """Optional second family of model. Google's free tier covers the text, not its web search."""
    base = os.environ.get("GEMINI_API", "https://generativelanguage.googleapis.com/v1beta")
    r = requests.post(f"{base}/models/{cfg['model']}:generateContent",
                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                      json={"contents": [{"parts": [{"text": prompt + "\n\nAnswer with one JSON object that follows "
                                                     "this schema:\n" + json.dumps(schema)}]}],
                            "generationConfig": {"responseMimeType": "application/json"}}, timeout=240)
    if not r.ok:
        raise ModelError(f"Gemini answered {r.status_code}")
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return extract_json("".join(p.get("text", "") for p in parts))
    except (KeyError, IndexError) as e:
        raise ModelError("Gemini sent no text") from e


def ask_openrouter(prompt: str, schema: dict, cfg: dict) -> dict:
    """Paid. Used only when there is no Claude login or it failed. Set a credit limit on the key itself."""
    r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                      headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                      json={"model": cfg["model"], "messages": [{"role": "user", "content": prompt +
                            "\n\nEnd your reply with one JSON object that follows this schema:\n" + json.dumps(schema)}]},
                      timeout=600)
    if not r.ok:
        raise ModelError(f"OpenRouter answered {r.status_code}")
    return extract_json(r.json()["choices"][0]["message"]["content"] or "")
