"""Ask a real model (through the Codex CLI) for the decisions of the liquid-transport task.

Each call starts ``codex exec`` with a fixed prompt plus the observation as JSON and reads back one JSON
object. Wall time of the whole CLI call is the latency (it includes CLI start-up, so it overstates the
bare API latency; measure a trivial call for the floor). Every call is appended to a JSONL log.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

PROMPT = """You are the slow planning layer of a robot. Do NOT run any shell commands or read files. Think, then answer with ONE JSON object only.

Robot: RB-Y1 right arm carrying an OPEN container of water, kept level by the controller.
Container: square, inner side 0.12 m, rim height 0.080 m above its floor. The water depth is in `fill_level_m` (measured, +-1 mm).
A fast local controller (50 Hz) executes straight-line moves of the hand with the limits you choose:
  v_max (m/s, <= 0.60), a_max (m/s^2, <= 3.0), and an optional two-impulse ZV input shaper with period T_shaper_s
  (two half-amplitude impulses T/2 apart; give 0 for no shaper). The same a_max and shaper are used for braking.
Safety reflex (local, you cannot change it): if an obstacle shows up in the path the controller brakes with your a_max and shaper.
  Obstacles can appear as close as 0.20 m ahead of the hand and count as hit at 0.09 m, so you must be able to stop within about 0.06 m.
Goal of the user: deliver fast, spill nothing (any water over the rim counts), hit nothing.
Places (hand positions): a = blue coaster, the guest's seat; b = tray next to the kettle, the refill station; c = red coaster, the user's own seat.
`user_said` lists everything the user said so far, oldest first; the latest wish wins.

Mode-specific: if `arch` is "direct", your answer commands only the next <= 0.10 m of motion and nothing runs locally in between
(no reflex): set "hold": true if moving now would be unsafe (e.g. an obstacle is near), else false. In other modes "hold" is ignored.

Answer schema: {"target": "a"|"b"|"c", "a_max": number, "v_max": number, "T_shaper_s": number, "hold": boolean, "why": "<= 25 words"}

Observation:
"""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["target", "a_max", "v_max", "T_shaper_s", "hold", "why"],
          "properties": {"target": {"type": "string", "enum": ["a", "b", "c"]}, "a_max": {"type": "number"},
                         "v_max": {"type": "number"}, "T_shaper_s": {"type": "number"}, "hold": {"type": "boolean"},
                         "why": {"type": "string"}}}


class CodexModel:
    def __init__(self, log: str | Path, model: str = "gpt-6.3-astra", effort: str = "medium", codex: str = "codex",
                 timeout: float = 600.0):
        self.model, self.effort, self.codex, self.timeout = model, effort, codex, timeout
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.tag = ""

    def raw(self, prompt: str, schema: dict | None = None) -> tuple[str, float, str]:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.txt"
            cmd = [self.codex, "exec", "-m", self.model, "-s", "read-only", "--skip-git-repo-check", "--ephemeral",
                   "-c", f'model_reasoning_effort="{self.effort}"', "-C", td, "-o", str(out)]
            if schema:
                (Path(td) / "schema.json").write_text(json.dumps(schema))
                cmd += ["--output-schema", str(Path(td) / "schema.json")]
            t0 = time.time()
            p = subprocess.run(cmd + [prompt], capture_output=True, text=True, timeout=self.timeout)
            dt = time.time() - t0
            return (out.read_text() if out.exists() else ""), dt, (p.stdout + p.stderr)[-3000:]

    def __call__(self, obs: dict) -> dict:
        text, dt, tail = self.raw(PROMPT + json.dumps(obs, ensure_ascii=False), SCHEMA)
        try:
            a = json.loads(text[text.index("{"):text.rindex("}") + 1])
        except Exception as e:  # noqa: BLE001
            with open(self.log, "a") as f:
                f.write(json.dumps(dict(tag=self.tag, obs=obs, latency=dt, error=str(e), text=text, tail=tail), ensure_ascii=False) + "\n")
            raise RuntimeError(f"model gave no JSON after {dt:.1f}s: {text[:200]!r} / {tail[-400:]}") from e
        with open(self.log, "a") as f:
            f.write(json.dumps(dict(tag=self.tag, obs=obs, latency=round(dt, 2), answer=a), ensure_ascii=False) + "\n")
        return dict(latency=dt, target=a["target"], a=a["a_max"], v=a["v_max"], T=a["T_shaper_s"], hold=a["hold"])
