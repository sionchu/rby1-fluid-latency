"""Latency sweep for the RB-Y1 liquid-transport task. Needs RBY1_SDK=<clone of RainbowRobotics/rby1-sdk>.

    RBY1_SDK=~/rby1-sdk python scripts/rby1_fluid_sweep.py --n 40 --out results/rby1_fluid
"""
import argparse
import json
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

LAT = [0.5, 1.0, 3.0, 7.0, 13.9, 18.56]
MODEL_ARCHS = ["direct", "sync", "event", "event_spec"]
_env = None


def job(a):
    global _env
    from rby1sim.env import Env
    from rby1sim.fluid_task import Episode, run
    if _env is None:
        _env = Env()
    arch, L, seed = a
    r = asdict(run(arch, L, Episode.sample(seed), _env))
    ep = asdict(Episode.sample(seed))
    r.update(fill=ep["fill"], has_change=ep["change_at"] is not None, has_obst=ep["obst_at"] is not None)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="results/rby1_fluid")
    ap.add_argument("--lat", type=float, nargs="*", default=LAT)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--archs", nargs="*", default=MODEL_ARCHS + ["none_slow", "none_fast"])
    a = ap.parse_args()
    jobs = [(arch, L, s) for arch in MODEL_ARCHS if arch in a.archs for L in a.lat for s in range(a.n)]
    jobs += [(arch, 0.0, s) for arch in ("none_slow", "none_fast") if arch in a.archs for s in range(a.n)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as p, open(out / "episodes.jsonl", "w") as f:
        for i, r in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            f.write(json.dumps(r) + "\n")
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
