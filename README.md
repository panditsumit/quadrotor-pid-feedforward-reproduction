# Quadrotor PID: reproduction, root cause and a feed-forward fix

A study of cascaded PID control for a quadrotor: reproduction, root cause and fix.

This repository reproduces the PID circle-tracking demo of
**Panerati et al., "Learning to Fly: a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control", IEEE/RSJ IROS 2021, pp. 7512–7519** ([arXiv:2103.02142](https://arxiv.org/abs/2103.02142)),
using the authors' open simulator [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones).

The paper shows PID tracking only as a figure. This project measures the error, finds its root cause from the Newton–Euler model, fixes it, and validates every number with a hand prediction.

## Key results

Crazyflie 2.x, cascaded PID (`DSLPIDControl`), circle of radius 0.3 m, 10 s per lap (0.19 m/s), height 0.5 m, 20 s runs, scored after 2 s.

| Case | Payload | Velocity feed-forward | RMS 3D error (cm) | Mean height error (cm) |
| --- | --- | --- | --- | --- |
| A: Baseline (paper demo) | None | No | 9.55 | +0.08 |
| B: +20% mass | +20% | No | 10.30 | −3.66 |
| C: Velocity feed-forward | None | Yes | **1.10** | +0.08 |
| D: Feed-forward + 20% mass | +20% | Yes | 3.79 | −3.66 |

| Hand prediction | Formula | Predicted | Measured |
| --- | --- | --- | --- |
| Lag behind target (A) | K_D / K_P = 0.2 / 0.4 | 0.50 s | 0.49 s |
| Along-track error (A) | (K_D / K_P) · V | 9.4 cm | 9.2 cm |
| Outward offset with feed-forward (C) | m r Ω² / K_P | 0.8 cm | 0.8 cm |
| Payload sag (B, D) | (0.2 m g − K_I · 0.15) / K_P,z | −3.6 cm | −3.7 cm |
| Sag decay, z clip raised to 1.2 | K_P,z / K_I,z | 25 s | ≈ 24 s |

**Root cause of the 9.55 cm error:** the demo passes zero target velocity, so the D term brakes the moving drone and it trails the target by K_D / K_P = 0.5 s. Passing the circle's real velocity removes the brake (−88%). An unknown payload is a different problem: the gravity feed-forward uses the wrong mass and the z integral is clipped at ±0.15, so the drone settles 3.7 cm low.

| Path and error, cases A and C | Height, all cases |
| --- | --- |
| ![](figures/fig2_path_and_error.png) | ![](figures/fig3_height.png) |

## Repository layout

| File | What it is |
| --- | --- |
| `pid_circle_repro.py` | Runs cases A–D, writes `results/results_summary.csv` and the two figures. Every line is commented. |
| `extra_checks.py` | Extra validation: wider z integral clip, faster circle, 50% payload, full aerodynamics (drag, ground effect, downwash). |
| `results/` | `results_summary.csv` and `extra_checks_output.txt`, the outputs used in the report. |
| `figures/` | Figures 2 and 3 of the report. |
| `environment.yml` | Conda environment (Python 3.12, pybullet from conda-forge). |

## How to run (about 10 minutes the first time)

pybullet has no prebuilt Mac wheel on PyPI, so install it from conda-forge. The current simulator code needs Python 3.12 or newer.

```sh
git clone https://github.com/panditsumit/quadrotor-pid-feedforward-reproduction.git
cd quadrotor-pid-feedforward-reproduction
conda env create -f environment.yml
conda activate drones
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
pip install --no-deps -e gym-pybullet-drones

python pid_circle_repro.py      # cases A–D, a few seconds
python extra_checks.py          # extra validation, about 10 seconds
```

Expected RMS errors: A 9.55, B 10.30, C 1.10, D 3.79 cm. Differences of about 0.1 cm across machines are normal.

## Credit and scope

- **Not modified, authors' work:** the simulator, the Crazyflie model (`cf2x.urdf`) and the `DSLPIDControl` controller, all from gym-pybullet-drones by Panerati et al. (University of Toronto Dynamic Systems Lab, University of Cambridge Prorok Lab). Please cite their paper.
- **Written for this project:** the test scripts, the feed-forward and payload experiments, the error measures, the hand predictions and the analysis.
- Simulation only: ideal state measurement, no sensor noise, no hardware test.

## Citation for the original work

```bibtex
@INPROCEEDINGS{panerati2021learning,
  title     = {Learning to Fly---a Gym Environment with PyBullet Physics for Reinforcement Learning of Multi-agent Quadcopter Control},
  author    = {Jacopo Panerati and Hehui Zheng and SiQi Zhou and James Xu and Amanda Prorok and Angela P. Schoellig},
  booktitle = {2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2021},
  pages     = {7512--7519}
}
```
