"""RB-Y1 upper body at a table, for timing experiments. Base welded, torso held, arms position-controlled.

Control period 20 ms (50 Hz), physics 2 ms. The arms are driven by damped-least-squares IK on a point
between the fingers, hand pointing down, through the model's own position actuators.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .model import load

TABLE_Z = 0.75  # table top height
DT = 0.02

# Ready pose (rad): torso leaning a little, elbows bent, hands above the near table edge.
TORSO = [0.0, 0.3, -0.9, 1.0, 0.0, 0.0]
ARM_R = [-0.35, -0.25, 0.0, -1.9, 0.0, 0.65, 0.0]
ARM_L = [-0.35, 0.25, 0.0, -1.9, 0.0, 0.65, 0.0]

SCENE_BASE = f"""
<option cone="elliptic" impratio="10"/>
<worldbody>
  <light pos="0.5 0 3" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
  <body name="table" pos="0.85 0 {TABLE_Z / 2}">
    <geom name="table_top" type="box" size="0.40 0.60 {TABLE_Z / 2}" rgba="0.55 0.4 0.3 1" friction="0.6 0.005 0.0001"/>
  </body>
  <camera name="overview" pos="2.3 -1.6 1.9" xyaxes="0.55 0.83 0 -0.42 0.28 0.86"/>
</worldbody>
<equality><weld name="fix_base" body1="base"/></equality>
"""
TABLE_X0, TABLE_X1 = 0.45, 1.25  # near / far edge
TABLE_Y = 0.60


class Env:
    def __init__(self, scene_xml: str = "", seed: int = 0):
        self.m = load(SCENE_BASE + scene_xml)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        m = self.m
        self.n_sub = round(DT / m.opt.timestep)
        # Only hands and forearms collide; everything else on the robot is visual here (base is welded).
        keep = {m.body(n).id for n in ("EE_BODY_R", "ee_finger_r1", "ee_finger_r2", "EE_BODY_L", "ee_finger_l1",
                                       "ee_finger_l2", "link_right_arm_6", "link_left_arm_6")}
        robot_bodies = {i for i in range(1, m.nbody) if m.body(i).name not in ("table",) and self._is_robot(i)}
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b in robot_bodies:
                if b in keep and m.geom_contype[g]:
                    m.geom_contype[g], m.geom_conaffinity[g] = 2, 1  # hits world objects (type 1), not itself
                else:
                    m.geom_contype[g] = m.geom_conaffinity[g] = 0
        self.act = {m.actuator(i).name: i for i in range(m.nu)}
        self.arm_j = {s: [m.joint(f"{s}_arm_{i}").id for i in range(7)] for s in ("right", "left")}
        self.arm_a = {s: [self.act[f"{s}_arm_{i + 1}_act"] for i in range(7)] for s in ("right", "left")}
        self.torso_a = [self.act[f"link{i}_act"] for i in range(1, 7)]
        self.torso_j = [m.joint(f"torso_{i}").id for i in range(6)]
        self.fing = {"right": ("ee_finger_r1", "ee_finger_r2"), "left": ("ee_finger_l1", "ee_finger_l2")}
        self.eeb = {"right": m.body("EE_BODY_R").id, "left": m.body("EE_BODY_L").id}
        self.q_cmd = {s: np.zeros(7) for s in ("right", "left")}
        self.grip = {"right": -30.0, "left": -30.0}
        self.t = 0.0
        self.reset_robot()

    def _is_robot(self, b: int) -> bool:
        m = self.m
        while b > 0:
            if m.body(b).name == "base":
                return True
            b = m.body_parentid[b]
        return False

    def reset_robot(self) -> None:
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for j, q in zip(self.torso_j, TORSO):
            d.qpos[m.jnt_qposadr[j]] = q
        for s, qs in (("right", ARM_R), ("left", ARM_L)):
            for j, q in zip(self.arm_j[s], qs):
                d.qpos[m.jnt_qposadr[j]] = q
            self.q_cmd[s] = np.array(qs, float)
        d.ctrl[:] = 0
        d.ctrl[self.torso_a] = TORSO
        self._write_ctrl()
        mujoco.mj_forward(m, d)
        self.t = 0.0

    def _write_ctrl(self) -> None:
        d = self.d
        for s in ("right", "left"):
            d.ctrl[self.arm_a[s]] = self.q_cmd[s]
            d.ctrl[self.act[f"{s}_finger_act"]] = self.grip[s]

    # ---- kinematics
    def tool(self, side: str) -> np.ndarray:
        a, b = self.fing[side]
        return 0.5 * (self.d.body(a).xpos + self.d.body(b).xpos)

    def _ik_step(self, side: str, target: np.ndarray, max_dq: float) -> None:
        """One DLS step on the commanded joints: tool point to target, hand z axis pointing up (fingers down)."""
        m, d = self.m, self.d
        # evaluate at the commanded configuration, not the measured one, so commands do not lag-wind
        qsave = d.qpos.copy()
        adr = [m.jnt_qposadr[j] for j in self.arm_j[side]]
        dof = [m.jnt_dofadr[j] for j in self.arm_j[side]]
        bid = self.eeb[side]
        lo, hi = m.jnt_range[self.arm_j[side]].T
        q0 = self.q_cmd[side].copy()
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(3):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = self.tool(side)
            mujoco.mj_jac(m, d, jp, jr, p, bid)
            z = d.xmat[bid].reshape(3, 3)[:, 2]
            e_rot = np.cross(z, [0, 0, 1.0])  # rotate hand z toward world +z (keeps a carried cup level)
            J = np.vstack([jp[:, dof], jr[:2][:, dof]])
            e = np.concatenate([target - p, e_rot[:2]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(5), e), lo, hi)
        dq = q - q0
        n = np.max(np.abs(dq))
        if n > max_dq:
            dq *= max_dq / n
        self.q_cmd[side] = q0 + dq
        d.qpos[:] = qsave
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

    def step(self, targets: dict[str, np.ndarray] | None = None, max_speed: float = 2.5) -> None:
        """Advance one control period. ``targets``: side -> tool xyz. ``max_speed`` rad/s joint limit."""
        for s, xyz in (targets or {}).items():
            if xyz is not None:
                self._ik_step(s, np.asarray(xyz, float), max_speed * DT)
        self._write_ctrl()
        mujoco.mj_step(self.m, self.d, self.n_sub)
        self.t += DT

    def render(self, w=960, h=720, cam="overview"):
        r = mujoco.Renderer(self.m, h, w)
        r.update_scene(self.d, camera=cam)
        img = r.render()
        r.close()
        return img
