"""Summarise a sweep from rby1_fluid_sweep.py: markdown table + two plots."""
import collections
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = Path(sys.argv[1])
R = [json.loads(l) for l in open(d / "episodes.jsonl")]
g = collections.defaultdict(list)
for r in R:
    g[(r["arch"], r["L"])].append(r)


def ci(k, n):  # Wilson 95 %
    if n == 0:
        return 0, 0
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


rows = ["| 구조 | 지연 L (s) | n | 성공률 (95% CI) | 평균 시간 (s) | 대기 비율 | 호출 수 | 흘림>1% | 충돌 | 목표 오류 |", "|---|---|---|---|---|---|---|---|---|---|"]
order = ["direct", "sync", "event", "event_spec", "none_slow", "none_fast"]
for arch in order:
    for (a, L), v in sorted(g.items(), key=lambda x: x[0][1]):
        if a != arch:
            continue
        n = len(v)
        k = sum(r["success"] for r in v)
        lo, hi = ci(k, n)
        m = lambda f: np.mean([f(r) for r in v])
        rows.append(f"| {arch} | {L:g} | {n} | {k / n:.0%} ({lo:.0%}~{hi:.0%}) | {m(lambda r: r['time']):.1f} | "
                    f"{m(lambda r: r['wait'] / r['time']):.0%} | {m(lambda r: r['calls']):.1f} | {m(lambda r: r['spilled'] > 0.01):.0%} | "
                    f"{m(lambda r: r['collided']):.0%} | {m(lambda r: not r['right_target']):.0%} |")
(d / "summary.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
col = {"direct": "#c0392b", "sync": "#e67e22", "event": "#2980b9", "event_spec": "#27ae60"}
for arch in col:
    Ls = sorted(L for (a, L) in g if a == arch)
    ax[0].plot(Ls, [np.mean([r["time"] for r in g[(arch, L)]]) for L in Ls], "o-", color=col[arch], label=arch)
    ax[1].plot(Ls, [np.mean([r["wait"] / r["time"] for r in g[(arch, L)]]) * 100 for L in Ls], "o-", color=col[arch], label=arch)
    ax[2].plot(Ls, [np.mean([r["success"] for r in g[(arch, L)]]) * 100 for L in Ls], "o-", color=col[arch], label=arch)
for a, ls in (("none_slow", "--"), ("none_fast", ":")):
    v = g[(a, 0.0)]
    ax[0].axhline(np.mean([r["time"] for r in v]), color="gray", ls=ls, label=a)
    ax[2].axhline(np.mean([r["success"] for r in v]) * 100, color="gray", ls=ls, label=a)
for x, t in zip(ax, ("Episode time (s)", "Share of episode spent waiting for the model (%)", "Success (%)")):
    x.set_xscale("log")
    x.set_xlabel("model latency per call L (s)")
    x.set_title(t)
    x.grid(alpha=0.3)
    x.legend(fontsize=8)
fig.suptitle("RB-Y1 liquid transport: where the slow model sits vs its latency")
fig.tight_layout()
fig.savefig(d / "latency_sweep.png", dpi=130)
