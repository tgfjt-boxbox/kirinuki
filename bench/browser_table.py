"""Markdown table of per-frame latency from repeated latency.html runs.

usage: python3 bench/browser_table.py RUN.json [RUN.json ...]

Each cell is the median over runs of that run's p50 (or p95) of with_readback_ms,
followed by the range over runs. Runs from different browsers or machines get separate rows.
"""
import json
import re
import statistics
import sys
from collections import defaultdict


def browser(user_agent: str) -> str:
    for name, pattern in [("Edge", r"Edg/(\d+)"), ("Chrome", r"Chrome/(\d+)"),
                          ("Firefox", r"Firefox/(\d+)"), ("Safari", r"Version/(\d+)[^ ]* Safari")]:
        m = re.search(pattern, user_agent)
        if m:
            return f"{name} {m.group(1)}" + (" headless" if "Headless" in user_agent else "")
    return user_agent


def cell(xs: list[float]) -> str:
    return f"{statistics.median(xs):.1f}（{min(xs):.1f}〜{max(xs):.1f}）"


def main(paths: list[str]) -> None:
    groups = defaultdict(lambda: {"p50": [], "p95": [], "errors": 0, "frames": 0})
    for path in paths:
        run = json.load(open(path))
        if run.get("error"):
            sys.exit(f"{path}: {run['error']}")
        env = f"{browser(run['userAgent'])}, {run.get('gpu', '?')}"
        for r in run["results"]:
            g = groups[(env, r["model"], r["mode"], r["input"])]
            g["p50"].append(r["with_readback_ms"]["p50"])
            g["p95"].append(r["with_readback_ms"]["p95"])
            g["errors"] += r["errors"]
            g["frames"] += r["frames"]
    print("| 環境 | モデル | delegate | 入力 | 回 | p50 ms | p95 ms | 失敗 / フレーム |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for (env, model, mode, inp), g in sorted(groups.items()):
        print(f"| {env} | {model} | {mode} | {inp} | {len(g['p50'])} | {cell(g['p50'])} | {cell(g['p95'])} "
              f"| {g['errors']} / {g['frames']} |")


if __name__ == "__main__":
    main(sys.argv[1:])
