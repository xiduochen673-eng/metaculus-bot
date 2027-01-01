"""Believable answers for any of the bot's answer schemas. Used by the pretend Claude and the pretend Gemini."""
import json, random, re
from datetime import datetime, timezone


def answer(prompt: str, schema: dict) -> dict:
    p, out = schema["properties"], {"research_brief": "Fact (2027-01-01, https://example.org).", "reasoning": "Base rate, then news."}
    if "ok" in p:
        return {"ok": True}
    if "probability_yes" in p:
        out["probability_yes"] = random.choice([55, 62, 70])
    elif "options" in p:
        names = json.loads(re.search(r"The options are: (\[.*?\])\. Give", prompt, re.S).group(1))
        w = [random.random() + .1 for _ in names]
        out["options"] = [{"name": n, "probability": 100 * x / sum(w)} for n, x in zip(names, w)]
    elif "values" in p:
        vals = re.search(r"one of these values: (.*?)\. Give", prompt, re.S).group(1).split(", ")
        w = [1 / (1 + abs(i - len(vals) * .3) ** 2) for i in range(len(vals))]
        out["values"] = [{"value": v, "probability": 90 * x / sum(w)} for v, x in zip(vals, w)]
        out["below_range"], out["above_range"] = 0, 10
    elif "percentiles" in p:
        lo, hi = map(float, re.search(r"TESTRANGE (\S+) (\S+)", prompt).groups())
        pts = [2.5, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97.5]
        v = [lo + (hi - lo) * (.3 + .4 * (x / 100)) for x in pts]
        if p["percentiles"]["items"]["properties"]["value"]["type"] == "string":
            v = [datetime.fromtimestamp(x, timezone.utc).date().isoformat() for x in v]
        out["percentiles"] = [{"percentile": a, "value": b} for a, b in zip(pts, v)]
    return out
