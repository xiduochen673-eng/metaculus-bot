"""The few Metaculus API calls the bot needs."""
from __future__ import annotations

import os
import time

import requests

BASE = os.environ.get("METACULUS_API", "https://www.metaculus.com/api")
TYPES = "binary,multiple_choice,numeric,discrete,date,group_of_questions"


def _call(method: str, path: str, **kw) -> requests.Response:
    headers = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
    last = "no answer"
    for attempt in range(5):
        try:
            r = requests.request(method, f"{BASE}{path}", headers=headers, timeout=40, **kw)
            if r.ok:
                return r
            last = f"{r.status_code} {r.text[:200]}"
            if r.status_code not in (408, 425, 429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(float(os.environ.get("RETRY_BASE", "2")) * 2 ** attempt)
    raise RuntimeError(f"Metaculus {method} {path}: {last}")


def whoami() -> dict:
    return _call("GET", "/users/me/").json()


def open_posts(tournament: str | int) -> list[dict]:
    posts, offset = [], 0
    while True:
        page = _call("GET", "/posts/", params={
            "tournaments": [tournament], "statuses": "open", "forecast_type": TYPES, "limit": 50,
            "offset": offset, "order_by": "scheduled_close_time", "include_description": "true"}).json()
        posts += page.get("results", [])
        offset += 50
        if not page.get("next") or offset > 400:
            return posts


def post_details(post_id: int) -> dict:
    return _call("GET", f"/posts/{post_id}/").json()


def questions_in(post: dict) -> list[dict]:
    """The questions of a post. A group's questions get the group's title and text, as the site shows them."""
    if post.get("question"):
        return [post["question"]]
    group = post.get("group_of_questions") or {}
    out = []
    for q in group.get("questions") or []:
        title, name = str(post.get("title") or ""), str(q.get("title") or q.get("label") or "")
        text = {k: q.get(k) or group.get(k) for k in ("description", "resolution_criteria", "fine_print")}
        out.append({**q, **text, "title": name if title and title in name else f"{title} ({name})" if title else name})
    return out


def last_forecast(q: dict) -> float | None:
    """When this bot last forecast the question, in seconds since 1970. None if it never did."""
    latest = (q.get("my_forecasts") or {}).get("latest") or {}
    if latest.get("forecast_values") is None:
        return None
    return float(latest.get("start_time") or 0)


def submit(question_id: int, kind: str, forecast) -> None:
    body = {"probability_yes": None, "probability_yes_per_category": None, "continuous_cdf": None}
    key = {"binary": "probability_yes", "multiple_choice": "probability_yes_per_category"}.get(kind, "continuous_cdf")
    body[key] = forecast
    _call("POST", "/questions/forecast/", json=[{"question": question_id, "source": "api", **body}])


def comment(post_id: int, text: str) -> None:
    _call("POST", "/comments/create/", json={"text": text, "parent": None, "included_forecast": True,
                                             "is_private": True, "on_post": post_id})
