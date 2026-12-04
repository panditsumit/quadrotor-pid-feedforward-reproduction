"""Reproduce and extend the PID circle-tracking demo of Panerati et al. (IROS 2021),
"Learning to Fly", using the authors' own simulator gym-pybullet-drones.

What this script does (4 test cases, about 1 second each):
  A: Baseline       - the paper's demo: PID tracks a circle, target velocity = 0
  B: +20% mass      - same, but the drone is secretly 20% heavier (unknown payload)
  C: Feed-forward   - same as A, but the controller is also given the target velocity
  D: Feed-forward + 20% mass - both changes together

Setup: one Crazyflie 2.x (CF2X), controller DSLPIDControl, circle radius 0.3 m,
one lap every 10 s, height 0.5 m, physics at 240 Hz, controller at 48 Hz.

The simulator and the controller are the authors' code, unchanged.
This test script (cases B-D, measures, figures) was written for this project.
Run:  python pid_circle_repro.py   (writes results/ and figures/)
"""

# ---------------------------------------------------------------- imports
import argparse                   # reads command-line options such as --outdir
import numpy as np                # arrays and maths (sin, cos, norm, mean)
import pybullet as p              # the physics engine; used here only to change the mass
import matplotlib
matplotlib.use("Agg")             # draw figures straight to PNG files, no window needed
import matplotlib.pyplot as plt   # plotting

# The three pieces we borrow from gym-pybullet-drones (authors' code, not modified):
from gym_pybullet_drones.utils.enums import DroneModel, Physics   # names for drone type and physics mode
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary        # the simulator environment for control tasks
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl  # the cascaded PID controller


# ---------------------------------------------------------------- run(): fly one test
def run(mass_factor=1.0,   # real mass / mass the controller believes (1.2 = 20% heavier payload)
        feedforward=False, # False: target velocity 0 (paper's demo). True: pass the circle's real velocity
        duration=20,       # flight time in seconds (20 s = two laps of the circle)
        sim_hz=240,        # physics steps per second (must be a whole multiple of ctrl_hz)
        ctrl_hz=48,        # controller updates per second (PID gains were tuned for 48 Hz)
        R=0.3,             # circle radius in metres
        H=0.5,             # flying height in metres
        period=10,         # seconds per lap; target speed V = 2*pi*R/period = 0.19 m/s
        physics=Physics.PYB,      # PYB = rigid body only; PYB_GND_DRAG_DW adds ground effect, drag, downwash
        ctrl_cls=DSLPIDControl):  # controller class (extra_checks.py passes a variant with a wider integral clip)
    """Fly one test and return time, drone position and target position at every control step."""

    # --- Start state of the drone
    init_xyz = np.array([[0.0, 0.0, H]])   # start hovering at (0, 0, H); shape (1, 3) because the simulator takes a list of drones
    init_rpy = np.zeros((1, 3))            # start level: roll = pitch = yaw = 0

    # --- Target circle, cut into one waypoint per control step
    n_wp = ctrl_hz * period                # 48 x 10 = 480 waypoints for one lap
    w = 2 * np.pi / period                 # angular speed of the target, Omega = 0.628 rad/s
    # Waypoint i is at angle theta_i = 2*pi*i/n_wp. The "+ pi/2" and "- R" shift the circle
    # so it starts at (0, 0), where the drone is; the centre is at (0, -R). Same formula as the authors' pid.py.
    tgt = np.array([[R * np.cos(2 * np.pi * i / n_wp + np.pi / 2),       # x of waypoint i
                     R * np.sin(2 * np.pi * i / n_wp + np.pi / 2) - R,   # y of waypoint i
                     H] for i in range(n_wp)])                           # z stays at H
    # Target velocity = time derivative of the circle above (d/dt of cos is -sin, times Omega).
    # Used only when feedforward=True (cases C and D).
    tvel = np.array([[-R * w * np.sin(2 * np.pi * i / n_wp + np.pi / 2),  # vx
                      R * w * np.cos(2 * np.pi * i / n_wp + np.pi / 2),   # vy
                      0.0] for i in range(n_wp)])                         # vz = 0 (flat circle)

    # --- Create the simulator
    env = CtrlAviary(drone_model=DroneModel.CF2X,   # Crazyflie 2.x in X layout (parameters from cf2x.urdf)
                     num_drones=1,                   # one drone, so no downwash
                     initial_xyzs=init_xyz,
                     initial_rpys=init_rpy,
                     physics=physics,                # default PYB: rigid-body physics only, no aero effects
                     pyb_freq=sim_hz,                # 240 Hz physics
                     ctrl_freq=ctrl_hz,              # 48 Hz control, so each env.step() runs 240/48 = 5 physics steps
                     gui=False,                      # no 3D window: runs fast, works on any machine
                     record=False,                   # do not save a video
                     obstacles=False)                # empty world
    cid = env.getPyBulletClient()                    # handle to this physics world, needed by pybullet calls

    # --- Hidden payload (cases B and D)
    if mass_factor != 1.0:
        # Read the drone body's current mass from PyBullet (link -1 = the main body) ...
        m0 = p.getDynamicsInfo(env.DRONE_IDS[0], -1, physicsClientId=cid)[0]
        # ... and make the simulated drone heavier. The controller is NOT told:
        # it read the mass (0.027 kg) from cf2x.urdf at start-up and keeps using it for its gravity term m*g.
        p.changeDynamics(env.DRONE_IDS[0], -1, mass=m0 * mass_factor, physicsClientId=cid)

    # --- Create the controller (authors' cascaded PID)
    ctrl = ctrl_cls(drone_model=DroneModel.CF2X)   # reads m, kF, kM from cf2x.urdf; gains are fixed inside

    # --- Storage and counters
    action = np.zeros((1, 4))   # motor speeds (RPM) for the 4 rotors; all zero before the first control step
    wp = 0                      # index of the current waypoint on the circle
    T, POS, TGT = [], [], []    # lists to record time, drone position, target position

    # --- Control loop: runs duration * ctrl_hz = 20 * 48 = 960 times
    for k in range(int(duration * ctrl_hz)):
        # 1) Move the physics forward 1/48 s with the current motor speeds; get the new state.
        #    obs[0] is drone 0's 20-number state: position (0:3), quaternion (3:7), roll-pitch-yaw (7:10),
        #    velocity (10:13), angular velocity (13:16), last action (16:20).
        #    Note: on the first pass action is all zeros, so the motors are off for 1/48 s -> small dip at the start.
        obs, *_ = env.step(action)

        # 2) Ask the PID for new motor speeds. It returns (rpm, position error, yaw error); we keep only rpm.
        action[0, :], _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,   # 1/48 s, used by the integral and derivative terms
            state=obs[0],                         # measured state of the drone
            target_pos=tgt[wp],                   # where the drone should be now
            target_rpy=init_rpy[0],               # keep level with yaw = 0
            # THE KEY LINE: with v_d = 0 the D term brakes the drone (0.5 s lag, case A);
            # with the real circle velocity the brake disappears (case C).
            target_vel=tvel[wp] if feedforward else np.zeros(3))

        # 3) Record this step
        T.append(k / ctrl_hz)            # time in seconds
        POS.append(obs[0][0:3].copy())   # drone position x, y, z (copy, so later steps do not overwrite it)
        TGT.append(tgt[wp].copy())       # target position at this step

        # 4) Move the target to the next waypoint; "% n_wp" wraps back to 0 after a full lap
        wp = (wp + 1) % n_wp

    env.close()                          # shut down this physics world
    return np.array(T), np.array(POS), np.array(TGT)   # convert lists to arrays for easy maths


# ---------------------------------------------------------------- metrics(): score one run
def metrics(T, POS, TGT, t_settle=2.0):
    """Return RMS 3D error, max 3D error and mean height error, ignoring the first t_settle seconds."""
    err = np.linalg.norm(POS - TGT, axis=1)   # 3D distance between drone and target at every step, in metres
    m = T >= t_settle                          # True for steps after 2 s (skip the start-up transient)
    return {
        "rms_3d_err_m": float(np.sqrt(np.mean(err[m] ** 2))),   # root-mean-square error: main score
        "max_3d_err_m": float(err[m].max()),                    # worst error after 2 s
        "mean_alt_err_m": float(np.mean(POS[m, 2] - TGT[m, 2])),  # average height error; negative = flying low
    }, err                                     # also return the full error curve for plotting


# ---------------------------------------------------------------- main: run all four cases
if __name__ == "__main__":                     # runs only when the file is executed, not when imported
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")   # base folder; CSV goes to <outdir>/results, figures to <outdir>/figures
    a = ap.parse_args()
    import os
    os.makedirs(f"{a.outdir}/results", exist_ok=True)   # create output folders if missing
    os.makedirs(f"{a.outdir}/figures", exist_ok=True)

    # The four test cases: (name, mass_factor, feedforward)
    cases = [("A: Baseline (paper demo)", 1.0, False),
             ("B: +20% mass", 1.2, False),
             ("C: Velocity feed-forward", 1.0, True),
             ("D: Feed-forward + 20% mass", 1.2, True)]

    res = {}                                   # results of each case, keyed by name
    for name, mf, ff in cases:
        T, POS, TGT = run(mass_factor=mf, feedforward=ff)   # fly the test
        met, err = metrics(T, POS, TGT)                      # score it
        res[name] = (T, POS, TGT, err, met)                  # keep everything for the figures
        print(name, {k: round(v, 4) for k, v in met.items()})  # show the scores in metres

    # --- Save the scores as a table (report Table 5.1), converted to centimetres
    import csv
    with open(f"{a.outdir}/results/results_summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["case", "rms_3d_err_cm", "max_3d_err_cm", "mean_alt_err_cm"])
        for name, (*_, met) in res.items():                  # "*_" skips T, POS, TGT, err; keeps met
            wr.writerow([name, round(met["rms_3d_err_m"]*100, 2), round(met["max_3d_err_m"]*100, 2),
                         round(met["mean_alt_err_m"]*100, 2)])

    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]   # line colours for cases A, B, C, D

    # --- Figure: path and error for cases A and C (report Figure 2)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))          # two plots side by side
    T0, P0, G0, *_ = res["A: Baseline (paper demo)"]
    ax[0].plot(G0[:, 0], G0[:, 1], "k--", lw=1.2, label="Target circle")   # the target, dashed black
    for (name, (T, POS, TGT, err, met)), c in zip(res.items(), cols):
        if "mass" in name:                                   # skip B and D in this figure
            continue
        ax[0].plot(POS[:, 0], POS[:, 1], lw=1.4, color=c, label=name)      # left: top view x-y of the flown path
        ax[1].plot(T, err * 100, lw=1.4, color=c,
                   label=f"{name} (RMS {met['rms_3d_err_m']*100:.1f} cm)")  # right: error in cm vs time
    ax[0].set(title="Top view of the flown path", xlabel="x (m)", ylabel="y (m)")
    ax[0].axis("equal")                                      # same scale on x and y, so the circle looks round
    ax[1].set(title="3D tracking error vs time", xlabel="time (s)", ylabel="error (cm)")
    for x in ax:
        x.grid(alpha=.3)
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/figures/fig2_path_and_error.png", dpi=150)

    # --- Figure: height vs time for all four cases (report Figure 3)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, (T, POS, *_)), c in zip(res.items(), cols):
        ax.plot(T, POS[:, 2], lw=1.4, color=c, label=name)   # z position over time
    ax.axhline(0.5, color="k", ls="--", lw=1, label="Target height 0.5 m")
    ax.set(title="Height vs time: effect of a 20% heavier drone", xlabel="time (s)", ylabel="z (m)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.outdir}/figures/fig3_height.png", dpi=150)
    print("saved figures")
