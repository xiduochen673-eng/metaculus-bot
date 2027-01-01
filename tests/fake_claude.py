#!/usr/bin/env python3
"""Stands in for the real `claude` command: checks how it is called, then prints the same kinds of lines."""
import json, os, pathlib, random, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from fake_answers import answer

args = sys.argv[1:]
prompt = sys.stdin.read()
get = lambda flag: args[args.index(flag) + 1]
schema = json.loads(get("--json-schema"))
assert get("--tools") == "WebSearch,WebFetch", "only web tools may be allowed"
assert get("--output-format") == "stream-json" and "--verbose" in args
assert "METACULUS_TOKEN" not in os.environ, "the Metaculus token must not reach the model's process"
if os.environ.get("FAKE_CLAUDE_LOG"):
    with open(os.environ["FAKE_CLAUDE_LOG"], "a") as f:
        f.write(json.dumps({"prompt": prompt, "args": args}) + "\n")
mode = os.environ.get("FAKE_CLAUDE_MODE", "good")
say = lambda **m: print(json.dumps(m), flush=True)
say(type="system", subtype="init", tools=["WebSearch", "WebFetch"])
limit = {"status": "allowed", "rateLimitType": "five_hour", "resetsAt": time.time() + 7200, "overageStatus": "rejected"}
if mode == "limit":
    say(type="rate_limit_event", rate_limit_info={**limit, "status": "rejected"})
    say(type="result", subtype="success", is_error=True, result="You've hit your session limit", total_cost_usd=0)
    sys.exit(1)
if mode == "credits":
    say(type="rate_limit_event", rate_limit_info={**limit, "overageStatus": "allowed", "isUsingOverage": True})
    time.sleep(30)                                           # the bot has to stop this before it costs anything
if mode == "flaky" and random.random() < 0.5:
    print("not json"); sys.exit(1)
say(type="rate_limit_event", rate_limit_info={**limit, "overageStatus": "allowed" if mode == "credits-on" else "rejected"})
say(type="assistant", message={"content": [{"type": "text", "text": "Looking."}]})
out = answer(prompt, schema)
if mode == "text":
    say(type="result", subtype="success", is_error=False, total_cost_usd=.4, result="Here it is:\n```json\n" + json.dumps(out) + "\n```")
else:
    say(type="result", subtype="success", is_error=False, total_cost_usd=.4, result="ok", structured_output=out)
