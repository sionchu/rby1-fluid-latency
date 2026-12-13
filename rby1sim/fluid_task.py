"""Carry a nearly full open container with the RB-Y1 right arm; compare where the slow model sits.

The arm is simulated in MuJoCo (RB-Y1 model, position actuators); the measured hand acceleration and
tilt drive a shallow-water solver for the liquid (rby1sim.slosh). The large model is NOT called: it
is replaced by a correct decision that arrives after a sampled latency, so the experiment isolates
timing and architecture, not model intelligence.

Architectures
  direct      model in the loop: every call returns one short motion chunk; nothing runs locally in between
  sync        model calls a local skill and waits for it; every event stops the skill and costs one call
  event       model is called only for language; a local watcher handles the obstacle by itself
  event_spec  as event, plus a local drafter guesses the interpretation and the arm starts slowly on the
              guess while the model thinks; the model's answer confirms or corrects it
  none_slow   no model: fixed target, conservative motion, local reflex
  none_fast   no model: fixed target, fast unshaped motion, local reflex
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .env import DT, Env
from .slosh import Slosh, first_mode_period

Z_CARRY = 0.95
START = np.array([0.50, -0.45, Z_CARRY])
TARGETS = {"a": np.array([0.50, -0.03, Z_CARRY]), "b": np.array([0.56, -0.20, Z_CARRY]), "c": np.array([0.46, -0.12, Z_CARRY])}
CUP_L, RIM = 0.12, 0.080

SLOW = dict(v=0.10, a=0.15, T=None)   # safe without knowing anything about the liquid
FAST_V, FAST_A = 0.60, 3.0            # what the arm can do
OBST_AHEAD = 0.20                     # an obstacle appears this far ahead of the hand
CONTACT = 0.09                        # hand-obstacle centre distance that counts as contact
STOP_ROOM = OBST_AHEAD - CONTACT - 0.05  # distance the model plans to be able to stop in
PLAN_MARGIN = 0.3                     # planned quasi-static surface rise as a fraction of the freeboard
CHUNK_M = 0.10                        # direct: longest motion per model call


class Mover:
    """Online straight-line reference with speed/acceleration limits and an optional ZV input shaper
    (two half impulses T/2 apart), which cancels the liquid's first mode if T is right."""

    def __init__(self, pos):
        self.ref = np.array(pos, float)   # shaped reference sent to IK
        self.u = np.array(pos, float)     # unshaped reference
        self.v = np.zeros(3)
        self.buf: deque = deque()
        self.delay = 0
        self.vs = np.zeros(3)             # last shaped velocity
        self.set(**SLOW)
        self.goal = self.u.copy()
        self.halt = False

    def set(self, v, a, T):
        """Change limits/shaper. Safe to call while moving: the reference stays continuous in position and
        velocity (a jump here would itself slosh the liquid)."""
        new_delay = 0 if not T else max(1, round(T / 2 / DT))
        if new_delay != self.delay:
            if new_delay:   # shaper on or retuned: fill its memory so the output velocity does not jump
                w = 2 * self.vs - self.v
                self.buf = deque([w.copy() for _ in range(new_delay)] + [self.v.copy()])
                self.u = self.ref + 0.5 * w * new_delay * DT  # u - ref = motion still queued in the shaper
            else:           # shaper off: carry on from the shaped reference at its current velocity
                self.buf = deque()
                self.u, self.v = self.ref.copy(), self.vs.copy()
        self.vmax, self.amax, self.T, self.delay = v, a, T, new_delay

    def step(self):
        d = self.goal - self.u
        dist = np.linalg.norm(d)
        speed = np.linalg.norm(self.v)
        want = 0.0 if self.halt else min(self.vmax, np.sqrt(2 * self.amax * dist))
        dirn = d / dist if dist > 1e-6 else (self.v / speed if speed > 1e-9 else np.zeros(3))
        dv = want * dirn - self.v
        n = np.linalg.norm(dv)
        if n > self.amax * DT:
            dv *= self.amax * DT / n
        self.v = self.v + dv
        if not self.halt and dist < 1e-4 and np.linalg.norm(self.v) < self.amax * DT * 2:
            self.v[:] = 0
            self.u = self.goal.copy()
        self.u = self.u + self.v * DT
        self.buf.append(self.v.copy())
        while len(self.buf) > self.delay + 1:
            self.buf.popleft()
        old = self.buf[0] if len(self.buf) > self.delay else np.zeros(3)
        vs = self.v if not self.delay else 0.5 * (self.v + old)
        self.vs = vs.copy()
        self.ref = self.ref + vs * DT
        if not self.delay:
            self.ref = self.u.copy()
        return self.ref

    def idle(self) -> bool:
        return np.linalg.norm(self.v) < 1e-6 and all(np.linalg.norm(b) < 1e-6 for b in self.buf)

    def stop_dist(self) -> float:
        s = np.linalg.norm(self.v)
        return s * s / (2 * self.amax) + (s * self.delay * DT / 2 if self.delay else 0.0)


@dataclass
class Episode:
    seed: int
    fill: float
    first: str                 # target named by the instruction
    change_at: float | None    # path progress at which the user changes the target (None: never)
    second: str | None
    obst_at: float | None      # path progress at which an obstacle appears ahead
    obst_s: float

    @staticmethod
    def sample(seed: int) -> "Episode":
        r = np.random.default_rng(seed)
        first = r.choice(list(TARGETS))
        ch = r.random() < 0.6
        ob = r.random() < 0.6
        return Episode(seed, float(r.uniform(0.060, 0.077)), str(first),
                       float(r.uniform(0.3, 0.7)) if ch else None,
                       str(r.choice([k for k in TARGETS if k != first])) if ch else None,
                       float(r.uniform(0.2, 0.6)) if ob else None, float(r.uniform(2.0, 4.0)))


@dataclass
class Result:
    arch: str
    L: float
    seed: int
    success: bool
    time: float
    spilled: float
    collided: bool
    right_target: bool
    timeout: bool
    calls: int
    wait: float                # seconds the arm stood still only because a model answer was pending
    peak: float = 0.0          # highest liquid level at a wall (m)
    log: list = field(default_factory=list)


PLACES = {"a": "blue coaster: the guest's seat", "b": "tray next to the kettle: the refill station",
          "c": "red coaster: the user's own seat"}
SAY_FIRST = {"a": "이 물컵 손님 앞에 놔줘. 흘리지 말고 최대한 빨리.", "b": "이 물컵 리필하게 주전자 쪽에 둬. 흘리지 말고 최대한 빨리.",
             "c": "이 물컵 내 자리에 줘. 흘리지 말고 최대한 빨리."}
SAY_CHANGE = {"a": "아, 거기 말고 손님한테 줘.", "b": "아니다, 물 더 채워야겠다. 주전자 옆에 둬.", "c": "아, 그냥 내가 마실게. 이쪽으로 줘."}


def run(arch: str, L: float, ep: Episode, env: Env | None = None, t_max: float = 150.0, drafter_acc: float = 0.7,
        trace: list | None = None, model=None) -> Result:
    """``model``: optional callable(obs: dict) -> dict(latency, target, a, v, T, hold). When given it replaces
    the stand-in: it is called when a request is sent (the simulation is paused meanwhile) and its measured
    latency is what the simulated robot waits."""
    env = env or Env()
    env.reset_robot()
    rng = np.random.default_rng(ep.seed * 7919 + hash(arch) % 1000 + int(L * 100))
    slosh = Slosh(L=CUP_L, fill=ep.fill, rim=RIM)
    for _ in range(60):  # go to the start pose before the clock starts
        env.step({"right": START})
    mv = Mover(env.tool("right"))
    t = 0.0
    truth = ep.first                     # what the user currently wants
    known: str | None = None             # target the controller is acting on
    pending: tuple | None = None         # (ready time, kind, payload)
    calls, wait = 0, 0.0
    obst: np.ndarray | None = None
    obst_until = -1.0
    obst_done = change_done = False
    collided = False
    blocked = False
    heard_change = False                 # an utterance the controller has not acted on yet
    settle = None
    prev_p, prev_v = env.tool("right").copy(), np.zeros(3)
    path0, total = mv.u.copy(), None
    log: list = []
    peak = 0.0

    def lat() -> float:
        return float(L * rng.lognormal(-0.03, 0.25))

    def model_params() -> dict:
        """What a physics-literate model would return after reading the fill level off the image (+-1 mm):
        shaper period from the first sloshing mode, acceleration from the freeboard (quasi-static surface
        slope a/g must stay below the rim), speed from the distance the reflex has to stop in."""
        fill = ep.fill + rng.normal(0, 0.001)
        T = first_mode_period(CUP_L, fill)
        k = np.pi / CUP_L
        scale = fill / (np.tanh(k * fill) / k)
        a = float(np.clip(PLAN_MARGIN * 9.81 * max(RIM - fill, 0.001) / (CUP_L / 2 * scale), 0.04, FAST_A))
        v = float(min(FAST_V, -a * T / 4 + np.sqrt((a * T / 4) ** 2 + 2 * a * STOP_ROOM)))
        return dict(v=v, a=a, T=T)

    def ask(kind: str, payload=None):
        nonlocal pending, calls, answer_params
        calls += 1
        if model is None:
            pending = (t + lat(), kind, payload)
            log.append((round(t, 2), f"ask {kind}"))
            return
        tool = env.tool("right")
        said = [SAY_FIRST[ep.first]] + ([SAY_CHANGE[ep.second]] if change_done else [])
        obs = dict(kind=kind, arch=arch, t=round(t, 2), user_said=said,
                   fill_level_m=round(ep.fill + float(rng.normal(0, 0.001)), 4),
                   hand_xyz=[round(float(x), 3) for x in tool], hand_speed=round(float(np.linalg.norm(prev_v)), 3),
                   current_target=known,
                   obstacle=None if obst is None else dict(distance_m=round(float(np.linalg.norm(obst - tool)), 3),
                                                           seconds_visible=round(t - (obst_until - ep.obst_s), 2)))
        dec = model(obs)
        answer_params = dict(v=float(np.clip(dec["v"], 0.01, FAST_V)), a=float(np.clip(dec["a"], 0.01, FAST_A)),
                             T=float(dec["T"]) if dec.get("T") and dec["T"] > 0.04 else None)
        tgt = dec["target"] if dec["target"] in TARGETS else (known or "a")
        pending = (t + dec["latency"], kind, (tgt, bool(dec.get("hold"))) if arch == "direct" else tgt)
        log.append((round(t, 2), f"ask {kind} -> {tgt} {answer_params} hold={dec.get('hold')} after {dec['latency']:.1f}s"))

    def guess(real: str) -> str:
        return real if rng.random() < drafter_acc else str(rng.choice([k for k in TARGETS if k != real]))

    uses_model = arch in ("direct", "sync", "event", "event_spec")
    answer_params: dict | None = None
    halt_wait = False                    # standing still because a model answer is needed
    chunk_active = False
    if arch == "none_slow":
        known = "a"
    elif arch == "none_fast":
        known = "a"
        mv.set(v=FAST_V, a=FAST_A, T=None)
    elif arch == "direct":
        ask("chunk", (truth, False))
    else:
        ask("plan", truth)
        if arch == "event_spec":
            known = guess(truth)
        else:
            halt_wait = True
    if known:
        mv.goal = TARGETS[known].copy()

    while t < t_max:
        tool = env.tool("right")
        # ---- world events, tied to progress along the first leg so they hit every architecture mid-motion
        if total is None:
            total = np.linalg.norm(TARGETS[ep.first] - path0)
        prog = np.linalg.norm(tool - path0) / total
        moving = np.linalg.norm(prev_v) > 0.03
        if ep.obst_at is not None and not obst_done and prog >= ep.obst_at and moving and np.linalg.norm(mv.goal - tool) > 0.03:
            d = prev_v / np.linalg.norm(prev_v)
            obst, obst_until, obst_done = tool + OBST_AHEAD * d, t + ep.obst_s, True
            log.append((round(t, 2), "obstacle appears"))
        if obst is not None and t >= obst_until:
            obst = None
            log.append((round(t, 2), "obstacle gone"))
        if ep.change_at is not None and not change_done and prog >= ep.change_at:
            truth, change_done, heard_change = ep.second, True, True
            log.append((round(t, 2), f"user: target -> {truth}"))

        # ---- model answers
        if pending and t >= pending[0]:
            _, kind, payload = pending
            pending = None
            log.append((round(t, 2), f"answer {kind}"))
            if arch == "direct":
                tgt, hold = payload
                known = tgt
                if not hold:
                    mv.set(**(answer_params if model else model_params()))
                    d = TARGETS[tgt] - mv.u
                    n = np.linalg.norm(d)
                    mv.goal = mv.u + d * min(1.0, CHUNK_M / n) if n > 1e-6 else mv.u.copy()
                    chunk_active = True
            else:
                known = payload
                mv.goal = TARGETS[known].copy()
                mv.set(**(answer_params if model else model_params()))
                halt_wait = False

        # ---- controller
        if arch == "direct":
            if chunk_active and mv.idle() and np.linalg.norm(mv.u - mv.goal) < 2e-3:
                chunk_active = False
            if pending is None and not chunk_active:
                done = known == truth and np.linalg.norm(TARGETS[truth] - tool) < 0.02
                if done and settle is None:
                    settle = t
                if not done:
                    seen = obst is not None and np.linalg.norm(obst - tool) < CHUNK_M + CONTACT + 0.03
                    ask("chunk", (truth, seen))   # snapshot of what the model sees when the request is sent
        else:
            if obst is not None and not blocked:
                room = np.linalg.norm(obst - tool) - CONTACT
                if room < mv.stop_dist() + 0.03 and np.linalg.norm(mv.v) > 1e-6:
                    blocked = True
                    log.append((round(t, 2), "reflex stop"))
                    if arch == "sync":            # the skill returns; the model decides what to do next
                        pending = None
                        halt_wait = True
                        ask("blocked", truth if change_done else known)
            if blocked and obst is None:
                blocked = False
            if uses_model and heard_change:
                heard_change = False
                pending = None                    # a newer request replaces a stale one
                if arch == "event_spec":          # drafter guesses, arm keeps going slowly on the guess
                    known = guess(truth)
                    mv.goal = TARGETS[known].copy()
                    # keep the acceleration/shaper already validated for this cup, only cap the speed
                    mv.set(v=min(mv.vmax, SLOW["v"]), a=mv.amax, T=mv.T)
                else:                             # stop gently and wait for the interpretation
                    halt_wait = True
                ask("retarget", truth)
            mv.halt = blocked or halt_wait
            at_goal = known is not None and np.linalg.norm(TARGETS[known] - tool) < 0.02 and mv.idle()
            if at_goal and pending is None and settle is None:
                settle = t
            if settle is not None and not (at_goal and pending is None):
                settle = None

        # ---- physics
        still = mv.idle() and np.linalg.norm(prev_v) < 2e-3
        waiting = pending is not None and (halt_wait or (arch == "direct" and not chunk_active))
        if waiting and still:
            wait += DT
            # fast-forward dead time: arm still, liquid calm, nothing can happen until the next timer
            if slosh.max_wall_height() - ep.fill < 2e-4:
                nxt = min(pending[0], obst_until if obst is not None else 1e9)
                if nxt - t > 0.2:
                    wait += nxt - t - DT
                    t = nxt
                    if trace is not None:
                        trace.append(dict(trace[-1], t=t)) if trace else None
                    continue
        ref = mv.step()
        env.step({"right": ref})
        p = env.tool("right")
        v = (p - prev_p) / DT
        acc = (v - prev_v) / DT
        up = env.d.xmat[env.eeb["right"]].reshape(3, 3)[:, 2]
        slosh.step(DT, acc[:2], up[:2])
        peak = max(peak, slosh.max_wall_height())
        if obst is not None and np.linalg.norm(p - obst) < CONTACT and np.linalg.norm(v) > 0.02:
            if not collided:
                log.append((round(t, 2), "COLLISION"))
            collided = True
        prev_p, prev_v = p.copy(), v
        if trace is not None:
            state = "blocked" if blocked else "waiting for model" if waiting and still else "done" if settle is not None else "moving"
            trace.append(dict(t=t, qpos=env.d.qpos.copy(), surf=slosh.surface().copy(), spilled=slosh.spilled, tool=p.copy(),
                              obst=None if obst is None else obst.copy(), known=known, truth=truth, state=state,
                              collided=collided, pending=pending is not None, speed=float(np.linalg.norm(v))))
        t += DT
        if settle is not None and t - settle > 1.5:
            break

    right = known == truth and np.linalg.norm(TARGETS[truth] - env.tool("right")) < 0.03
    timeout = settle is None
    ok = right and not timeout and not collided and slosh.spilled < 0.01
    return Result(arch, L, ep.seed, bool(ok), round(t, 2), round(slosh.spilled, 4), collided, bool(right), timeout,
                  calls, round(wait, 2), round(peak, 4), log)
