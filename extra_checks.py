"""Extra validation runs reported in Section 5.4 of the report ("Additional validation").

(1) Integral clip on z raised from 0.15 to 1.2, case D, 120 s: the payload sag decays
    with time constant K_P,z / K_I,z = 1.25 / 0.05 = 25 s.
(2) Faster circle (period 5 s) with and without feed-forward, and a 50% payload.
(3) Full aerodynamics: PYB_DRAG and PYB_GND_DRAG_DW physics modes, cases A and C.

The authors' DSLPIDControl is not edited on disk: check (1) builds a subclass whose
position loop is the same code with only the clip value changed.
Run:  python extra_checks.py
"""
import inspect
import textwrap
import numpy as np

import gym_pybullet_drones.control.DSLPIDControl as dsl_module
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import Physics
from pid_circle_repro import run, metrics


def controller_with_z_clip(clip):
    """Return a DSLPIDControl subclass whose z integral clip is +/-clip instead of +/-0.15."""
    src = textwrap.dedent(inspect.getsource(DSLPIDControl._dslPIDPositionControl))
    assert "-0.15, .15" in src, "clip line not found; the upstream code may have changed"
    src = src.replace("-0.15, .15", f"-{clip}, {clip}")
    ns = {}
    exec(src, vars(dsl_module), ns)                      # same globals as the original module
    return type(f"DSLPIDControlClip{clip}", (DSLPIDControl,),
                {"_dslPIDPositionControl": ns["_dslPIDPositionControl"]})


def cm(x):
    return round(100 * x, 2)


if __name__ == "__main__":
    # (1) Raise the z integral clip and watch the payload sag decay
    T, P, G = run(mass_factor=1.2, feedforward=True, duration=120, ctrl_cls=controller_with_z_clip(1.2))
    print("(1) Case D, z clip 1.2: mean height error per 10 s window")
    for t0 in (20, 40, 60, 90, 110):
        m = (T >= t0) & (T < t0 + 10)
        print(f"    {t0:>3}-{t0 + 10:<3} s: {cm(np.mean(P[m, 2] - 0.5)):+.2f} cm")

    # (2) Faster circle and a heavier payload
    for ff in (False, True):
        met, _ = metrics(*run(period=5, feedforward=ff))
        print(f"(2) period 5 s, feed-forward={ff}: RMS {cm(met['rms_3d_err_m'])} cm")
    met, _ = metrics(*run(mass_factor=1.5))
    print(f"(2) 50% payload: mean height error {cm(met['mean_alt_err_m'])} cm")

    # (3) Aerodynamic effects switched on
    for phys in (Physics.PYB, Physics.PYB_DRAG, Physics.PYB_GND_DRAG_DW):
        for ff in (False, True):
            met, _ = metrics(*run(feedforward=ff, physics=phys))
            print(f"(3) {phys.name:<16} feed-forward={ff}: RMS {cm(met['rms_3d_err_m'])} cm")
