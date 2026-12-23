"""Run Original Koopman MPC for Table 6 or the six-dimensional tank comparison."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "examples"
TERMINAL = "LMI"  # "LMI" or "Q" for all selected cases.

# Directory, target, control steps.
CASES = {
    "D1": ("Duffing", "1", 1000),
    "D2": ("Duffing", "0.5", 1000),
    "V1": ("VDP", "1", 1000),
    "V2": ("VDP", "-1", 1000),
    "T1": ("Tank", "1", 3000),
    "T6": ("Tank", "1", 3000),
}
PAPER_CASES = ["D1", "D2", "V1", "V2", "T1"]


class Model(NamedTuple):
    filename: str
    train_horizon: int
    seed: int
    epochs: int
    selected: int
    mpc_horizon: int
    warmup: int
    lmi_weight: float  # Duffing uses epsilon. VDP and tanks use a scalar weight.
    dimension: int
    sha256: str


# Both targets share the same oscillator model.
MODELS = {
    "Duffing": Model("model.pt", 10, 78, 300, 291, 10, 99, 100, 8,
                     "c4273fec186d30c9d7ba3aa0c0716ecbf60f8d340907565f414d8c02bbec4602"),
    "VDP": Model("model_final.pt", 10, 30, 300, 300, 10, 0, 150, 8,
                 "fffe50a25273b71a7e8e4f2f50f13cc2dfb15cac45b2a312925836306bef7042"),
    "Tank": Model("model.pt", 20, 55, 100, 95, 20, 0, 20, 10,
                  "7026dd2cc77836ffff840e79502823c817fc16b6fa4452d97e5f3fc8c3c74267"),
    "Tank6": Model("model_6.pt", 20, 55, 100, 99, 20, 0, 20, 6,
                   "0286cfc4fb394df49d38f1862c6f00c3a5481f43ef9dceb5dd469558b8c49630"),
}


def model_for(key):
    return MODELS["Tank6" if key == "T6" else CASES[key][0]]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", type=str.upper, choices=CASES, default=PAPER_CASES.copy(),
                   help="Default: the five Table 6 cases. Use --case T1 T6 to compare tank dimensions.")
    p.add_argument("--steps", type=int, help="Override the run length, e.g. 150 for a quick check.")
    p.add_argument("--mode", choices=["Original"], default="Original", help=argparse.SUPPRESS)
    p.add_argument("--terminal", choices=["LMI", "Q"], default=TERMINAL,
                   help="Online LMI with Q fallback or fixed Q (default: %(default)s).")
    p.add_argument("--warmup", type=int, help="Number of initial Q moves before the first LMI. "
                   "Defaults: 99 for Duffing, 0 for VDP and both tanks.")
    p.add_argument("--train", action="store_true", help="Train once per selected model on the CPU.")
    p.add_argument("--epochs", type=int, help="Override epochs for --train.")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--out", type=Path, help="A new results folder. Default: runs/<timestamp>.")
    args = p.parse_args()
    if args.terminal not in ("Q", "LMI"):
        p.error('Set TERMINAL to "LMI" or "Q".')
    if len(set(args.case)) != len(args.case):
        p.error("Select each case only once.")
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be positive.")
    if args.epochs is not None and (not args.train or args.epochs < 1):
        p.error("--epochs requires --train and a positive number.")
    if args.warmup is not None and (args.warmup < 0 or args.terminal != "LMI"):
        p.error("--warmup requires a nonnegative count with --terminal LMI.")
    return args


def command(key, args, folder, trained):
    system, target, steps = CASES[key]
    model = model_for(key)
    script = CODE / system / f"{system.lower()}_kmae_mpc.py"
    cmd = [sys.executable, "-u", str(script), "--target", target, "--terminal", args.terminal,
           "--device", "cpu", "--no-show", "--out", str(folder),
           "--steps", str(args.steps or steps), "--train-horizon", str(model.train_horizon),
           "--mpc-horizon", str(model.mpc_horizon)]
    if args.terminal == "LMI":
        cmd += ["--warmup", str(model.warmup if args.warmup is None else args.warmup),
                "--lmi-epsilon" if system == "Duffing" else "--lmi-weight", str(model.lmi_weight)]
    if args.no_plots:
        cmd += ["--no-plots"]
    if system == "Tank":
        cmd += ["--tank-dim", str(model.dimension)]
    if args.train and model not in trained:
        cmd += ["--seed", str(model.seed), "--epochs", str(args.epochs or model.epochs)]
    else:
        weights = trained[model] if args.train else CODE / system / model.filename
        if not weights.is_file():
            raise SystemExit(f"Missing checkpoint {weights}. Restore it or use --train.")
        if not args.train and hashlib.sha256(weights.read_bytes()).hexdigest() != model.sha256:
            raise SystemExit(f"Unexpected checkpoint {weights}. Expected seed {model.seed}, epoch "
                             f"{model.selected}. Restore the bundled file or use --train.")
        cmd += ["--checkpoint", str(weights)]
    return cmd


def execute(cmd, logpath):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    with logpath.open("x", encoding="utf-8") as log:
        log.write(json.dumps(cmd, ensure_ascii=False) + "\n")
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as job:
            for line in job.stdout:
                log.write(line)
                step = re.match(r"k=\s*(\d+)", line)
                if (line.startswith(("Epoch", "1. ", "3. ")) or
                        step and int(step[1]) % 100 == 0):
                    print("  " + line.rstrip(), flush=True)
                    log.flush()
    if job.returncode:
        print(logpath.read_text(encoding="utf-8")[-2000:], file=sys.stderr)
        raise SystemExit(f"Run failed. See {logpath}")


def summarize(key, folder, args):
    import numpy as np
    system, target, steps = CASES[key]
    info = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    scores = info["Tracking"]
    n = args.steps or steps
    model = model_for(key)
    solver = "MOSEK" if args.terminal == "LMI" else "none"
    epoch = info.get("SelectedEpoch", info.get("FinalEpoch"))
    if (info["Terminal"] != args.terminal or info["LiftDimension"] != model.dimension
            or info["TrainHorizon"] != model.train_horizon
            or info["MpcHorizon"] != model.mpc_horizon or info["Solver"] != solver
            or info["SkipLmi"] != (args.terminal == "Q") or (not args.train and epoch != model.selected)):
        raise ValueError(f"{key}: simulation settings differ from the requested model or controller")
    penalty = "DeltaU" if system == "Tank" else "UminusUr"
    warmup = model.warmup if args.warmup is None else args.warmup
    if args.terminal == "Q":
        warmup = n
    if (info["Warmup"] != warmup
            or info["LmiStateWeight"] != model.lmi_weight
            or (system == "Duffing" and info["LmiEpsilon"] != model.lmi_weight)):
        raise ValueError(f"{key}: unexpected Original terminal settings")
    with np.load(folder / "tracking.npz") as data:
        x, u, plan = data["X"], data["U"], data["PlannedInput"]
        y = x[1:, int(system == "Tank")]
        error = y - float(target)
        if (x.shape != (n+1, 2) or u.shape != (n,) or not np.isfinite(x).all()
                or plan.shape != (n, info["MpcHorizon"]) or info["Reference"][0] != float(target)
                or info["Mode"] != args.mode or info["InputPenalty"] != penalty
                or not np.isfinite(plan).all() or not np.allclose(plan[:, 0], u)
                or data["UseTrueUr"].any() or info["UrSource"] != "online"):
            raise ValueError(f"{key}: incomplete trajectory or unexpected reference input")
        if np.max(np.abs(plan)) > {"Duffing": 2, "VDP": 6, "Tank": 8}[system] + 1e-6:
            raise ValueError(f"{key}: input bound exceeded")
        if system == "Tank" and info["PumpIncrementLimit"] is not None:
            raise ValueError(f"{key}: the paper has no pump rate constraint")
        accepted = data["LmiAccepted"]
        warm = np.arange(n) < warmup
        if not np.array_equal(data["LmiStatus"] == "warmup", warm) or accepted[warm].any():
            raise ValueError(f"{key}: inconsistent LMI warmup")
        tail = int(np.logical_and.accumulate(accepted[::-1]).sum())
        start = n - tail + 1 if tail else None
        if scores["LmiAcceptedFromStep"] != start:
            raise ValueError(f"{key}: inconsistent start of continuous LMI acceptance")
        columns = [np.arange(1, n+1), x[1:], u, data["UReference"], error, accepted]
        header = "step,x1,x2,u,ur,y_minus_target,lmi_accepted"
        if penalty == "DeltaU":
            du = np.diff(plan, axis=1, prepend=np.r_[info["InitialInput"], u[:-1]][:, None])
            if (data["InputPenalty"].item() != penalty or not np.allclose(data["PlannedDeltaU"], du)
                    or not np.allclose(data["DeltaU"], du[:, 0])
                    or not np.allclose(data["InputIncrementCost"], data["R"] * np.sum(du**2, axis=1))):
                raise ValueError(f"{key}: inconsistent input increments")
            columns.append(du[:, 0])
            header += ",delta_u"
        np.savetxt(folder / "trajectory.csv", np.column_stack(columns), delimiter=",",
                   header=header, comments="", fmt="%.15g")
    return dict(case=key, system=system, mode=args.mode, input_penalty=penalty, terminal=args.terminal, solver=solver,
                training="fresh" if args.train else "bundled", seed=model.seed,
                epochs=(args.epochs or model.epochs) if args.train else model.epochs, epoch=epoch,
                warmup=info["Warmup"], lmi_weight=info["LmiStateWeight"],
                NK=info["LiftDimension"], S=info["TrainHorizon"], N=info["MpcHorizon"], steps=n, target=target,
                final_y=y[-1], abs_error=abs(error[-1]), tail_rmse=np.sqrt(np.mean(error[-100:]**2)),
                peak_u=np.abs(u).max(), lmi_accepted_from_step=start)


def main():
    args = arguments()
    out = (args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if out.exists():
        raise SystemExit(f"Choose a new --out folder to preserve previous runs: {out}")
    if args.terminal == "LMI":
        import cvxpy
        if cvxpy.MOSEK not in cvxpy.installed_solvers():
            raise SystemExit("Terminal LMI design requires MOSEK and a valid license. "
                             "Install requirements.txt or use --terminal Q.")
    out.mkdir(parents=True)
    print(f"Results: {out}", flush=True)
    trained = {}
    with (out / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for key in args.case:
            folder = out / key
            cmd = command(key, args, folder, trained)
            print(f"\n[{key}] {CASES[key][0]}   target {CASES[key][1]}   {args.mode} / {args.terminal}", flush=True)
            execute(cmd, out / f"{key}.log")
            if args.train:
                trained.setdefault(model_for(key), folder / "model.pt")
            row = summarize(key, folder, args)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            start = row["lmi_accepted_from_step"]
            if start is not None:
                status = f"LMI accepted from move {start} through {row['steps']}"
            elif row["warmup"] >= row["steps"]:
                status = "Fixed Q throughout"
            else:
                status = "No accepted LMI on the final move"
            print(f"  |error|={row['abs_error']:.6g}   tail RMSE={row['tail_rmse']:.6g}   {status}", flush=True)
    print(f"\nSummary: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
