import os

import numpy as np
import pytest

from rby1sim.slosh import Slosh, first_mode_period


@pytest.mark.parametrize("L,h", [(0.12, 0.05), (0.12, 0.07), (0.10, 0.06)])
def test_first_mode_frequency_matches_linear_theory(L, h):
    s = Slosh(L=L, fill=h, rim=1.0, drag=0.0)
    s.step(0.05, (0.3, 0.0))
    tr = []
    for _ in range(3000):
        s.step(0.002)
        tr.append(s.surface()[-1].mean() - h)
    f = np.fft.rfftfreq(len(tr), 0.002)
    peak = f[np.abs(np.fft.rfft(tr)).argmax()]
    assert abs(peak - 1 / first_mode_period(L, h)) < 0.17 + 1e-9  # one FFT bin


def test_mass_conserved_and_static_slope():
    s = Slosh(rim=1.0, drag=2.0)
    for _ in range(4000):
        s.step(0.002, (0.5, 0.0))
    assert abs(s.h.sum() / s.vol0 - 1) < 1e-12
    surf = s.surface()
    slope = (surf[-1].mean() - surf[0].mean()) / (s.L - s.dx)
    assert slope == pytest.approx(-0.5 / 9.81 * s.scale, rel=0.02)


def test_small_tilt_does_not_grow():
    s = Slosh(fill=0.07, rim=1.0)
    h = []
    for _ in range(1000):
        s.step(0.02, (0, 0), (0.0075, 0.0))
        h.append(s.max_wall_height() - 0.07)
    assert max(h) < 0.002 and h[-1] < 0.001


def test_hard_start_spills_gentle_does_not():
    a, b = Slosh(fill=0.07, rim=0.08), Slosh(fill=0.07, rim=0.08)
    for i in range(150):
        a.step(0.02, (3.0 if i < 10 else 0.0, 0.0))
        b.step(0.02, (0.1 if i < 10 else 0.0, 0.0))
    assert a.spilled > 0.05 and b.spilled == 0.0


@pytest.mark.skipif(not os.environ.get("RBY1_SDK"), reason="needs a clone of rby1-sdk in RBY1_SDK")
def test_fluid_episode_runs():
    from rby1sim.fluid_task import Episode, run
    r = run("event", 1.0, Episode(0, 0.065, "b", None, None, None, 3.0))
    assert r.success and r.calls == 1


def test_mover_param_switch_mid_motion_is_bumpless_and_ends_on_goal():
    from rby1sim.fluid_task import DT, SLOW, Mover
    for first, second in ((SLOW, dict(v=0.3, a=0.8, T=0.4)), (dict(v=0.3, a=0.8, T=0.4), SLOW),
                          (dict(v=0.3, a=0.8, T=0.4), dict(v=0.2, a=0.5, T=0.3))):
        m = Mover([0.0, 0.0, 0.0])
        m.set(**first)
        m.goal = np.array([0.4, 0.1, 0.0])
        prev, vprev, jump = m.ref.copy(), None, 0.0
        for i in range(1500):
            if i == 60:
                m.set(**second)
            r = m.step().copy()
            v = (r - prev) / DT
            if vprev is not None:
                jump = max(jump, np.linalg.norm(v - vprev) / DT)
            prev, vprev = r, v
        assert np.linalg.norm(m.ref - m.goal) < 2e-3, (first, second, m.ref)
        assert jump < 2.5 * max(first["a"], second["a"]) + 1e-6, jump  # no acceleration spike at the switch
