# Koopman MPC with Online Model Updates

The examples use Koopman-based model predictive control (MPC) to track setpoints in nonlinear systems with time-varying parameters. After each control move, the controller updates the linear predictor and output map using recursive least squares while keeping the pretrained encoder fixed.

This repository contains the code for the paper *Learning model predictive control of nonlinear systems with time-varying parameters using Koopman operator*.

## Requirements

The simulations run on the CPU and were tested on **64-bit Windows with Python 3.10.20**. The package versions are pinned in [requirements.txt](./requirements.txt).

- NumPy 2.2.5 and SciPy 1.15.3 for numerical computation
- PyTorch 2.9.0 for the learned models and Matplotlib 3.10.9 for plotting
- CVXPY 1.7.5 and MOSEK 11.2.2 for the terminal weight design

The default mode (`--terminal LMI`) computes the terminal weight online by solving a linear matrix inequality (LMI). It requires a **valid MOSEK license**.

## Quick start

In a terminal at the repository root, activate a Python 3.10 environment. Install the dependencies once, then run the five cases from Table 6 with the supplied model weights.

```bash
python -m pip install -r requirements.txt
python run.py
```

To run a single case, use `python run.py --case V1`.

## Default configuration

[run.py](./run.py) runs the cases sequentially for 7,000 control steps in total. The plant parameters change after step 100 in each case. Select a system below to open its script for tuning or debugging.

- **[Duffing](./examples/Duffing/duffing_kmae_mpc.py)** (`D1`, `D2`) — 8 lifted states, a 10-step prediction horizon and 1,000 steps per case.
- **[Van der Pol](./examples/VDP/vdp_kmae_mpc.py)** (`V1`, `V2`) — 8 lifted states, a 10-step prediction horizon and 1,000 steps per case.
- **[Cascaded tanks](./examples/Tank/tank_kmae_mpc.py)** (`T1`) — 10 lifted states, a 20-step prediction horizon and 3,000 steps.

In [run.py](./run.py), `CASES` lists the targets and run lengths, and `MODELS` specifies the checkpoints, horizons and warmup settings. The [archive/](./archive) folder contains the code I uploaded previously.

## Results

The implementation achieves accurate tracking in all five cases using the initial states and setpoints specified in Table 6.

The terminal shows the output directory, the final absolute tracking error and the root mean square error (RMSE) over the last 100 steps for each case.

Each run creates a new `runs/<timestamp>/` folder. Open `summary.csv` for the metrics or `<case>/tracking.png` for a tracking plot. The corresponding trajectory is in `<case>/trajectory.csv`.

Compare the default run with [reference.csv](./examples/reference.csv). The additional `T6` row uses a six-dimensional tank model and is separate from the five default cases.

## Errata

A list of corrections to the paper is maintained in [`ERRATA.md`](./ERRATA.md). Sincere apologies for any confusion caused by these errors.

The main theoretical conclusions continue to hold under the revised conditions specified therein.
