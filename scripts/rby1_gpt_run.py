"""Run liquid-transport episodes with a real model called through Codex, record traces, optionally render a video.

    RBY1_SDK=~/rby1-sdk python scripts/rby1_gpt_run.py --out out --seeds 0 3 --archs event_spec sync direct
    RBY1_SDK=~/rby1-sdk python scripts/rby1_gpt_run.py --out out --video 0 --speed 4
"""
import argparse
import json
import pickle
import subprocess
from dataclasses import asdict
from pathlib import Path

from rby1sim.env import Env
from rby1sim.fluid_task import Episode, run
from rby1sim.gpt_model import CodexModel

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, nargs="*", default=[])
ap.add_argument("--archs", nargs="*", default=["event_spec", "sync", "direct"])
ap.add_argument("--model", default="gpt-6.3-astra")
ap.add_argument("--effort", default="medium")
ap.add_argument("--codex", default="codex")
ap.add_argument("--probe", type=int, default=0, help="time N trivial calls (CLI + API floor)")
ap.add_argument("--video", type=int, default=None, help="seed to render")
ap.add_argument("--speed", type=float, default=8.0, help="playback speed while nothing moves")
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
gpt = CodexModel(out / "calls.jsonl", a.model, a.effort, a.codex)

if a.probe:
    ts = []
    for _ in range(a.probe):
        txt, dt, tail = gpt.raw('Reply with exactly {"ok":true}. Do not run commands.')
        ts.append(round(dt, 2))
        print("probe", dt, txt[:60].replace("\n", " "), flush=True)
        if not txt:
            print(tail)
    (out / "probe.json").write_text(json.dumps(ts))

env = Env() if a.seeds else None
for seed in a.seeds:
    ep = Episode.sample(seed)
    for arch in a.archs + ["none_slow", "none_fast"]:
        f = out / f"trace_{seed}_{arch}.pkl"
        if f.exists():
            continue
        tr = []
        gpt.tag = f"{seed}/{arch}"
        try:
            r = run(arch, 0.0, ep, env, trace=tr, model=None if arch.startswith("none") else gpt, t_max=400.0)
        except Exception as e:  # noqa: BLE001
            print("FAILED", seed, arch, e, flush=True)
            continue
        d = asdict(r)
        d.update(episode=asdict(ep))
        with open(out / "episodes.jsonl", "a") as g:
            g.write(json.dumps(d, ensure_ascii=False) + "\n")
        pickle.dump(tr, open(f, "wb"))
        print(seed, arch, "ok" if r.success else "FAIL", f"t={r.time} spill={r.spilled} coll={r.collided} right={r.right_target} calls={r.calls} wait={r.wait}", flush=True)

if a.video is not None:
    import numpy as np
    from PIL import Image, ImageDraw

    from rby1sim.viz import Tile, Viz
    names = {"direct": "1  Direct: model commands every move", "sync": "2  Sync: model calls a skill and waits",
             "event_spec": "3  Event-driven + speculative start", "none_fast": "4  No model, fast and blind"}
    order = [k for k in names if (out / f"trace_{a.video}_{k}.pkl").exists()]
    traces = {k: pickle.load(open(out / f"trace_{a.video}_{k}.pkl", "rb")) for k in order}
    T = max(tr[-1]["t"] for tr in traces.values()) + 1.5
    viz = Viz()
    tiles = {k: Tile() for k in order}
    fdir = out / f"frames_{a.video}"
    if fdir.exists():
        for f in fdir.glob("*.png"):
            f.unlink()
    fdir.mkdir(exist_ok=True)
    idx = {k: 0 for k in order}

    def active(k, t):
        """Something worth watching at 1x: the arm moves, the liquid sloshes, or droplets are in the air."""
        tr, i = traces[k], idx[k]
        if i >= len(tr) - 1 and t > tr[-1]["t"] + 1.0:
            return False
        fr = tr[i]
        return fr["speed"] > 0.004 or np.ptp(fr["surf"]) > 0.0015 or bool(tiles[k].drops)

    t, fi, still_done = 0.0, 0, False
    while t < T:
        for k in order:
            tr = traces[k]
            while idx[k] + 1 < len(tr) and tr[idx[k] + 1]["t"] <= t:
                idx[k] += 1
        speed = 1.0 if any(active(k, t) for k in order) else a.speed
        imgs = []
        for k in order:
            tr = traces[k]
            done = idx[k] == len(tr) - 1 and t >= tr[-1]["t"]
            fr = dict(tr[idx[k]], t=min(t, tr[-1]["t"] + 3.0), state="done" if done else tr[idx[k]]["state"])
            imgs.append(np.asarray(viz.frame(fr, names[k], min(t, tr[-1]["t"]), tiles[k])))
        rows = [np.hstack(imgs[i:i + 2]) for i in range(0, len(imgs), 2)]
        if len(rows) > 1 and rows[-1].shape[1] != rows[0].shape[1]:
            rows[-1] = np.hstack([rows[-1], np.zeros_like(imgs[0])])
        full = Image.fromarray(np.vstack(rows))
        dr = ImageDraw.Draw(full, "RGBA")
        W, H = full.size
        txt = "1x  real time" if speed == 1.0 else f">> {speed:g}x  (nothing moving)"
        dr.rectangle([W // 2 - 310, H // 2 - 42, W // 2 - 6, H // 2 - 4], fill=(15, 15, 15, 235))
        dr.text((W // 2 - 300, H // 2 - 37), txt, fill=(255, 255, 255) if speed == 1.0 else (250, 200, 80), font=viz.f_m)
        full.save(fdir / f"{fi:05d}.png")
        if not still_done and any(tl.flash > 0.6 for tl in tiles.values()) and t > 3:
            full.save(out / f"still_{a.video}.png")
            still_done = True
        fi += 1
        t += speed / a.fps
    mp4 = out / f"rby1_fluid_seed{a.video}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(fdir / "%05d.png"),
                    "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
    print("video", mp4, "sim", round(T, 1), "s, frames", fi, "=", round(fi / a.fps, 1), "s")
