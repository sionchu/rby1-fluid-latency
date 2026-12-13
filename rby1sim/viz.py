"""Render recorded episodes (fluid_task.run(..., trace=[])): robot, cup with water columns, droplets and a
puddle for spilled water, an obstacle, plus a 2-D cross-section inset of the liquid surface."""
from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import TABLE_Z, Env
from .fluid_task import CUP_L, RIM, TARGETS

NV = 16          # water columns per side (the solver grid)
ND = 80          # droplets that can be in the air at once
NP = 40          # puddle discs
COL = {"a": "0.2 0.4 0.9 1", "b": "0.75 0.75 0.75 1", "c": "0.9 0.2 0.2 1"}
CUP_DROP = 0.05  # rim sits this far below the tool point
WATER = [0.10, 0.45, 0.95, 0.9]


def scene_xml() -> str:
    w, t = CUP_L / 2, 0.003
    walls = "".join(
        f'<geom type="box" pos="{x} {y} {RIM / 2}" size="{sx} {sy} {RIM / 2}" rgba="0.95 0.98 1 0.22" contype="0" conaffinity="0"/>'
        for x, y, sx, sy in ((w + t, 0, t, w + 2 * t), (-w - t, 0, t, w + 2 * t), (0, w + t, w, t), (0, -w - t, w, t)))
    # each column gets its own offset in the XML: a geom declared at the body origin is compiled as
    # "same frame as body" and later changes to geom_pos would be ignored
    cols = "".join(
        f'<geom name="w{i * NV + j}" type="box" pos="{(i + 0.5) * CUP_L / NV - w} {(j + 0.5) * CUP_L / NV - w} 0.03" '
        f'size="{w / NV} {w / NV} 0.03" rgba="0.1 0.45 0.95 0.9" contype="0" conaffinity="0"/>'
        for i in range(NV) for j in range(NV))
    rim = "".join(
        f'<geom type="box" pos="{x} {y} {RIM}" size="{sx} {sy} 0.0015" rgba="1 1 1 0.9" contype="0" conaffinity="0"/>'
        for x, y, sx, sy in ((w + t, 0, t, w + 2 * t), (-w - t, 0, t, w + 2 * t), (0, w + t, w, t), (0, -w - t, w, t)))
    stands = ""
    for k, p in TARGETS.items():
        top = p[2] - CUP_DROP - RIM
        stands += (f'<geom type="box" pos="{p[0]} {p[1]} {(TABLE_Z + top) / 2}" size="0.07 0.07 {(top - TABLE_Z) / 2}" '
                   f'rgba="{COL[k]}" contype="0" conaffinity="0"/>')
    drops = "".join(f'<body name="d{i}" mocap="true" pos="0 0 -1"><geom type="sphere" size="0.007" rgba="0.1 0.5 1 1" '
                    f'contype="0" conaffinity="0"/></body>' for i in range(ND))
    pud = "".join(f'<body name="p{i}" mocap="true" pos="0 0 -1"><geom name="pg{i}" type="cylinder" size="0.02 0.001" '
                  f'rgba="0.1 0.45 0.95 0.8" contype="0" conaffinity="0"/></body>' for i in range(NP))
    return f"""<worldbody>
  <body name="cup" mocap="true" pos="0 0 -1"><geom type="box" pos="0 0 -0.002" size="{w + 2 * t} {w + 2 * t} 0.002" rgba="0.95 0.98 1 0.5" contype="0" conaffinity="0"/>{walls}{rim}{cols}</body>
  <body name="obst" mocap="true" pos="0 0 -1"><geom type="sphere" size="0.06" rgba="1 0.5 0.1 0.9" contype="0" conaffinity="0"/></body>
  {stands}{drops}{pud}
</worldbody>"""


class Tile:
    """Per-episode visual state: droplets in flight and the puddle."""

    def __init__(self):
        self.drops: list[list] = []   # [pos, vel]
        self.puddle: list[list] = []  # [xy, radius]
        self.last_spill = 0.0
        self.last_t = None
        self.last_tool = None
        self.flash = 0.0
        self.rng = np.random.default_rng(0)

    def update(self, fr: dict) -> None:
        t = fr["t"]
        dt = 0.0 if self.last_t is None else max(0.0, min(t - self.last_t, 0.1))
        vel = np.zeros(3) if self.last_tool is None or dt <= 0 else (fr["tool"] - self.last_tool) / dt
        d = fr["spilled"] - self.last_spill
        if d > 1e-5:
            s = fr["surf"]
            edge = np.full_like(s, -1.0)
            edge[0], edge[-1], edge[:, 0], edge[:, -1] = s[0], s[-1], s[:, 0], s[:, -1]
            i, j = np.unravel_index(edge.argmax(), s.shape)
            n = s.shape[0]
            local = np.array([(i + 0.5) / n - 0.5, (j + 0.5) / n - 0.5]) * CUP_L
            out = local / (np.linalg.norm(local) + 1e-9)
            base = fr["tool"] - [0, 0, CUP_DROP]
            for _ in range(int(np.clip(d * 600, 1, 6))):
                p = base + [local[0] + out[0] * 0.01, local[1] + out[1] * 0.01, 0.0] + self.rng.normal(0, 0.006, 3)
                v = vel + np.array([out[0], out[1], 0.6]) * self.rng.uniform(0.25, 0.6)
                self.drops.append([p, v])
            self.drops = self.drops[-ND:]
            self.flash = 1.0
        keep = []
        for p, v in self.drops:
            v[2] -= 9.81 * dt
            p += v * dt
            if p[2] <= TABLE_Z + 0.002:
                on_table = 0.45 < p[0] < 1.25 and abs(p[1]) < 0.6
                if on_table:
                    for q in self.puddle:
                        if np.linalg.norm(q[0] - p[:2]) < 0.03:
                            q[1] = min(q[1] + 0.004, 0.06)
                            break
                    else:
                        if len(self.puddle) < NP:
                            self.puddle.append([p[:2].copy(), 0.012])
            else:
                keep.append([p, v])
        self.drops = keep
        self.flash = max(0.0, self.flash - dt / 1.2)
        self.last_spill, self.last_t, self.last_tool = fr["spilled"], t, fr["tool"].copy()


class Viz:
    def __init__(self, w=800, h=600):
        self.env = Env(scene_xml())
        m = self.env.m
        m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
        m.vis.quality.shadowsize = 4096
        self.r = mujoco.Renderer(m, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.62, 142.0, -24.0
        self.look = None
        self.cup, self.obst = m.body("cup").mocapid[0], m.body("obst").mocapid[0]
        self.wg = [m.geom(f"w{i}").id for i in range(NV * NV)]
        self.dm = [m.body(f"d{i}").mocapid[0] for i in range(ND)]
        self.pm = [m.body(f"p{i}").mocapid[0] for i in range(NP)]
        self.pg = [m.geom(f"pg{i}").id for i in range(NP)]
        self.w, self.h = w, h

        def font(sz):
            for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
                try:
                    return ImageFont.truetype(f, sz)
                except OSError:
                    pass
            return ImageFont.load_default()
        self.f_s, self.f_m, self.f_b, self.f_xl = font(17), font(22), font(28), font(54)

    def frame(self, fr: dict, title: str, clock: float, tile: Tile) -> Image.Image:
        env, m, d = self.env, self.env.m, self.env.d
        tile.update(fr)
        d.qpos[:len(fr["qpos"])] = fr["qpos"]
        cup_pos = fr["tool"] - [0, 0, CUP_DROP + RIM]
        d.mocap_pos[self.cup] = cup_pos
        d.mocap_pos[self.obst] = fr["obst"] if fr["obst"] is not None else [0, 0, -1]
        s = fr["surf"]
        over = s >= RIM - 2e-4
        for i in range(NV):
            for j in range(NV):
                g = self.wg[i * NV + j]
                h = float(np.clip(s[i, j], 0.002, RIM + 0.004))
                m.geom_size[g][2] = h / 2
                m.geom_pos[g][2] = h / 2
                edge = i in (0, NV - 1) or j in (0, NV - 1)
                m.geom_rgba[g] = [1.0, 0.15, 0.15, 1.0] if edge and over[i, j] else WATER
        for k in range(ND):
            d.mocap_pos[self.dm[k]] = tile.drops[k][0] if k < len(tile.drops) else [0, 0, -1]
        for k in range(NP):
            if k < len(tile.puddle):
                d.mocap_pos[self.pm[k]] = [*tile.puddle[k][0], TABLE_Z + 0.0015]
                m.geom_size[self.pg[k]][0] = tile.puddle[k][1]
            else:
                d.mocap_pos[self.pm[k]] = [0, 0, -1]
        mujoco.mj_forward(m, d)
        target = cup_pos + [0, 0, 0.06]
        self.cam.lookat[:] = target
        self.r.update_scene(d, camera=self.cam)
        img = Image.fromarray(self.r.render())
        dr = ImageDraw.Draw(img, "RGBA")
        W, H = img.size
        # title bar
        dr.rectangle([0, 0, W, 40], fill=(15, 15, 15, 235))
        dr.text((10, 5), title, fill=(255, 255, 255), font=self.f_b)
        # status bar
        st = fr["state"]
        colr = {"waiting for model": (255, 80, 80), "blocked": (250, 170, 40), "done": (70, 210, 110)}.get(st, (255, 255, 255))
        label = {"waiting for model": "WAITING FOR MODEL", "blocked": "STOPPED: OBSTACLE", "done": "DONE", "moving": "MOVING"}[st]
        if fr["pending"] and st == "moving":
            label += "  (model thinking in background)"
        dr.rectangle([0, H - 44, W, H], fill=(15, 15, 15, 235))
        dr.text((10, H - 38), f"{clock:5.1f} s   {label}", fill=colr, font=self.f_m)
        # spill meter
        sp = fr["spilled"] * 100
        bad = sp >= 1.0
        dr.rectangle([W - 250, 48, W - 8, 122], fill=(15, 15, 15, 215), outline=(230, 60, 60) if bad else (90, 90, 90), width=3)
        dr.text((W - 240, 52), "SPILLED", fill=(200, 200, 200), font=self.f_s)
        dr.text((W - 240, 70), f"{sp:4.1f} %", fill=(255, 70, 70) if bad else (120, 220, 140) if sp < 0.05 else (250, 200, 80), font=self.f_xl.font_variant(size=44))
        if tile.flash > 0:
            a = int(255 * min(1.0, tile.flash * 1.5))
            dr.text((W // 2 - 95, 52), "SPILL!", fill=(255, 60, 60, a), font=self.f_xl)
        if fr["collided"]:
            dr.text((10, 50), "COLLISION", fill=(255, 60, 60), font=self.f_b)
        self._inset(dr, s, W, H)
        return img

    def _inset(self, dr: ImageDraw.ImageDraw, s: np.ndarray, W: int, H: int) -> None:
        """Side view of the liquid: highest surface across the cup along the axis that is sloshing most."""
        px, py = s.max(1), s.max(0)
        prof = px if np.ptp(px) >= np.ptp(py) else py
        x0, y0, w, h = 10, H - 44 - 190, 230, 180
        dr.rectangle([x0, y0, x0 + w, y0 + h], fill=(15, 15, 15, 215), outline=(90, 90, 90), width=2)
        dr.text((x0 + 8, y0 + 4), "cup cross-section", fill=(200, 200, 200), font=self.f_s)
        cx0, cx1, yb = x0 + 25, x0 + w - 25, y0 + h - 14
        sc = (h - 60) / (RIM * 1.15)                       # px per metre, vertical
        yr = yb - RIM * sc
        n = len(prof)
        xs = [cx0 + (cx1 - cx0) * (i + 0.5) / n for i in range(n)]
        pts = [(cx0, yb)] + [(cx0, yb - min(prof[0], RIM * 1.12) * sc)] + [(x, yb - min(p, RIM * 1.12) * sc) for x, p in zip(xs, prof)] \
            + [(cx1, yb - min(prof[-1], RIM * 1.12) * sc), (cx1, yb)]
        dr.polygon(pts, fill=(40, 130, 240, 255))
        dr.line([(cx0, yr - 14), (cx0, yb), (cx1, yb), (cx1, yr - 14)], fill=(235, 235, 235), width=3)
        for xx in range(int(cx0) - 14, int(cx1) + 14, 10):  # rim level, dashed
            dr.line([(xx, yr), (xx + 5, yr)], fill=(255, 90, 90), width=2)
        dr.text((cx1 - 26, yr - 20), "rim", fill=(255, 120, 120), font=self.f_s)
        gap = (RIM - prof.max()) * 1000
        dr.text((x0 + 8, y0 + 24), "OVER THE RIM" if gap <= 0.2 else f"{gap:4.1f} mm below rim",
                fill=(255, 70, 70) if gap <= 0.2 else (250, 200, 80) if gap < 3 else (120, 220, 140), font=self.f_s)
