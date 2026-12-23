"""Cascaded tanks with KMAE and tracking MPC (Chen et al., 2024, Sec. 5.3)."""
from __future__ import annotations

import argparse
import copy
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

# Avoid duplicate OpenMP runtimes on Windows.
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
from torch import nn

SYSTEM = "tank"
NZ = 10

# MPC and terminal weight
TERMINAL = "LMI"  # "LMI" or "Q".
MPC_HORIZON = 20
Q_WEIGHT = 10.0
Q = Q_WEIGHT * np.eye(1)
R = 1e-3
Q_LMI_WEIGHT = 20.0  # The augmented LMI leaves the previous input unweighted.
LMI_WARMUP = 0
LMI_MARGIN = 1e-6

# Online identification
RLS_AB_COV = 1e4
RLS_C_COV = 1e4

# Simulation
TS, SWITCH = 1.0, 100
STEPS = 3000
CASES = {1.0: ([0.0, 0.0], [1.0])}
TARGET = 1.0

# Constraints
UMIN, UMAX = -8.0, 8.0

# Training and prediction
CHECKPOINT = None
DEVICE = "cpu"
SEED = 55
EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3
N_TRAJ, T = 100, 100
ALPHA = (1.0, 1.0, 1.0, 1e-6)
H = 20  # Training horizon.
N_TEST = 20
PLOT_HORIZONS = (10, 20, 50)
DTYPE = torch.float64


def plant_parameters(changed):
    return (0.53, 0.3, 0.1, 0.35) if changed else (0.5, 0.4, 0.2, 0.3)


def true_equilibrium_input(r, changed):
    """Compute the nominal or switched equilibrium input for comparison."""
    k1, k2, k3, k4 = plant_parameters(changed)
    return (k1 * k4) / (k2 * k3) * np.sqrt(r)


def plant_step(x, u, changed=False):
    """Apply Eq. (46) and clip negative levels to zero."""
    k1, k2, k3, k4 = plant_parameters(changed)
    x1, x2 = x[..., 0], x[..., 1]
    r1, r2 = np.sqrt(np.maximum(x1, 0.0)), np.sqrt(np.maximum(x2, 0.0))
    y = np.stack((x1 - k1 * r1 + k2 * u, x2 + k3 * r1 - k4 * r2), axis=-1)
    return np.maximum(y, 0.0)


def trajectories(count, seed, device, length=T):
    """Sample independent trajectories before the parameter switch."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-5, 5, size=(count, length, 1))
    x = np.empty((count, length + 1, 2))
    x[:, 0] = rng.uniform(0, 2, size=(count, 2))
    for k in range(length):
        x[:, k + 1] = plant_step(x[:, k], u[:, k, 0])
    return tuple(torch.as_tensor(v, dtype=DTYPE, device=device) for v in (x, u))


def mlp(n_in, n_out):
    return nn.Sequential(
        nn.Linear(n_in, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, n_out),
    )


class KMAE(nn.Module):
    def __init__(self, feature_dim=NZ):
        super().__init__()
        self.nz = feature_dim
        self.encoder = mlp(2, feature_dim)
        self.decoder = mlp(feature_dim, 2)

    def lift(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


def edmdc(z, u):
    """Fit [A B] on all transitions with gradients enabled."""
    nz = z.shape[-1]
    v = torch.cat((z[:, :-1], u), dim=-1).reshape(-1, nz + 1)
    y = z[:, 1:].reshape(-1, nz)
    ab = (y.T @ v) @ torch.linalg.pinv(v.T @ v, hermitian=True)
    return ab[:, :nz], ab[:, nz:]


def rollout(z0, controls, a, b):
    """Predict from z0 using only the supplied inputs."""
    z = z0
    pred = []
    for u_j in controls.unbind(dim=1):
        z = z @ a.T + u_j @ b.T
        pred.append(z)
    return torch.stack(pred, dim=1)


def window_indices(ids, length, horizon):
    windows = length - horizon + 1
    traj, start = ids // windows, ids % windows
    times = start[:, None] + torch.arange(horizon, device=ids.device)
    return traj, start, times


def kmae_loss(net, x, u, ids, horizon):
    z = net.lift(x)
    a, b = edmdc(z, u)
    i, t, times = window_indices(ids, u.shape[1], horizon)
    z0 = z[i, t]
    zhat = rollout(z0, u[i[:, None], times], a, b)
    target = (i[:, None], times + 1)
    rec = (net.decode(z0) - x[i, t]).square().sum(-1).mean()
    latent = (zhat - z[target]).square().sum(-1).mean()
    pred = (net.decode(zhat) - x[target]).square().sum(-1).mean()
    reg = sum(p.abs().sum() + p.square().sum() for p in net.parameters())
    terms = torch.stack((rec, latent, pred, reg))
    return terms @ terms.new_tensor(ALPHA), terms


@torch.no_grad()
def identify(net, data):
    x, u = data
    z = net.lift(x)
    a, b = edmdc(z, u)
    z0, x0 = z[:, :-1].reshape(-1, net.nz), x[:, :-1].reshape(-1, 2)
    c = (x0.T @ z0) @ torch.linalg.pinv(z0.T @ z0, hermitian=True)
    return a, b, c


@torch.no_grad()
def forecasts(net, abc, data, horizon):
    a, b, c = abc
    x, u = data
    ids = torch.arange(len(x) * (u.shape[1] - horizon + 1), device=x.device)
    i, t, times = window_indices(ids, u.shape[1], horizon)
    controls = u[i[:, None], times]
    z0 = net.lift(x[i, t])
    zhat = rollout(z0, controls, a, b)
    yhat = net.decode(zhat)
    true = x[i[:, None], times + 1]

    def rmse(y):
        return (y - true).square().mean(dim=0).sqrt()

    return {"true": true, "decoded": yhat, "linear": zhat @ c.T, "latent": zhat,
            "x0": x[i, t], "z0": z0, "inputs": controls, "rmse": rmse(yhat),
            "linear_rmse": rmse(zhat @ c.T)}


def train(args, device):
    torch.manual_seed(args.seed)
    horizon = args.train_horizon
    length = max(T, horizon)
    train_data = trajectories(N_TRAJ, args.seed, device, length)
    val_data = trajectories(10, args.seed + 1, device, length)
    net = KMAE(args.tank_dim).to(device=device, dtype=DTYPE)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    n = N_TRAJ * (length - horizon + 1)
    best, checkpoint = np.inf, None
    history = []
    start_time = perf_counter()
    for epoch in range(args.epochs):
        lr = LR * 0.5 ** ((3 * epoch) // args.epochs)
        optimizer.param_groups[0]["lr"] = lr
        net.train()
        sums = torch.zeros(5, device=device, dtype=DTYPE)
        for ids in torch.randperm(n, device=device).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss, terms = kmae_loss(net, *train_data, ids, horizon)
            loss.backward()
            optimizer.step()
            sums += len(ids) * torch.cat((terms.detach(), loss.detach().view(1)))
        net.eval()
        abc = identify(net, train_data)
        val = forecasts(net, abc, val_data, horizon)
        score = val["rmse"].square().mean().sqrt().item()
        values = (sums / n).tolist()
        if not np.isfinite(values + [score]).all():
            raise FloatingPointError(f"Nonfinite loss in epoch {epoch + 1}")
        history.append([epoch + 1, lr, *values, score])
        if score < best:
            best = score
            checkpoint = {
                "weights": copy.deepcopy(net.state_dict()),
                "A": abc[0], "B": abc[1], "C": abc[2], "epoch": epoch + 1,
                "system": SYSTEM, "seed": args.seed, "horizon": horizon, "sample_time": TS, "alpha": ALPHA,
                "batch_size": BATCH_SIZE, "initial_lr": LR,
            }
        print(f"Epoch {epoch+1:2d}/{args.epochs}  loss {values[-1]:.5g}  "
              f"validation RMSE {score:.5g}  {perf_counter()-start_time:.1f} s")
    checkpoint["history"] = history
    return checkpoint


def load_and_test(args, out, device):
    if args.checkpoint is None:
        if args.train_horizon is None:
            args.train_horizon = H
        print(f"1. Training {SYSTEM} on {device}, {N_TRAJ} x {max(T,args.train_horizon)} nominal transitions, S={args.train_horizon}")
        ckpt = train(args, device)
    else:
        print(f"1. Reusing {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if ckpt.get("system") != SYSTEM or ckpt["sample_time"] != TS:
        raise ValueError(f"Use a {SYSTEM} checkpoint with sample time {TS}.")
    if args.train_horizon is not None and args.train_horizon != ckpt["horizon"]:
        raise ValueError("The checkpoint uses a different training horizon.")
    args.train_horizon = ckpt["horizon"]
    steps = args.train_horizon
    net = KMAE(args.tank_dim).to(device=device, dtype=DTYPE)
    if ckpt["weights"]["encoder.4.weight"].shape[0] != args.tank_dim:
        raise ValueError("The encoder dimension in the checkpoint differs from --tank-dim.")
    net.load_state_dict(ckpt["weights"])
    net.eval()
    abc = tuple(ckpt[key] for key in ("A", "B", "C"))
    nz = net.nz
    if [tuple(v.shape) for v in abc] != [(nz, nz), (nz, 1), (2, nz)]:
        raise ValueError("Invalid A, B or C dimensions.")
    print(f"2. Independent test of epoch {ckpt['epoch']} on {N_TEST} unseen trajectories")
    longest = max(PLOT_HORIZONS)
    test_data = trajectories(N_TEST, ckpt["seed"] + 2, device, max(T, steps, longest))
    test = forecasts(net, abc, test_data, steps)
    pred = {key: value.cpu().numpy() for key, value in test.items()}
    x, u = test_data
    starts = forecasts(net, abc, (x[:, :longest + 1], u[:, :longest]), longest)
    pred["plot_horizons"] = np.asarray(PLOT_HORIZONS)
    for key in ("x0", "inputs", "true", "decoded", "rmse", "linear", "linear_rmse"):
        pred["plot_" + key] = starts[key].cpu().numpy()
    if not (np.isfinite(pred["plot_decoded"]).all() and np.isfinite(pred["plot_linear"]).all()):
        raise FloatingPointError("Nonfinite forecast from a test initial condition.")
    print(f"Open-loop examples from {len(x)} initial conditions, forecast steps {PLOT_HORIZONS}")
    history = np.asarray(ckpt["history"])
    torch.save(ckpt, out / "model.pt")
    np.savetxt(out / "training.csv", history, delimiter=",", comments="",
               header="epoch,lr,reconstruction,latent,prediction,regularization,total,validation_rmse")
    np.savez_compressed(out / "predictions.npz", **pred)
    if not np.isfinite(pred["decoded"]).all():
        raise FloatingPointError("Nonfinite open-loop prediction. Inspect the learned A and horizon.")
    np.savetxt(out / "forecast_rmse.csv", np.c_[np.arange(1, steps + 1), pred["rmse"], pred["linear_rmse"]],
               delimiter=",", comments="", header="step,decoder_x1,decoder_x2,linear_x1,linear_x2")
    print(f"Test windows {len(pred['true'])}, open-loop steps {steps}, last-step RMSE {pred['rmse'][-1]}")
    return net.cpu(), tuple(v.cpu().numpy() for v in abc), pred, history, ckpt["epoch"]


def symmetric(m):
    return 0.5 * (m + m.T)


def increment_model(a, b):
    """Augment z with the previous pump input."""
    return (np.block([[a, b], [np.zeros((1, len(a))), np.ones((1, 1))]]),
            np.vstack((b, [[1.]])))


class TerminalLMI:
    """Bound the pump input over the terminal ellipsoid."""

    def __init__(self, weight, nz=NZ):
        import cvxpy as cp

        self.cp = cp
        self.n = nz + 1
        mask = np.eye(self.n)
        mask[-1, -1] = 0.0
        self.root_q = np.sqrt(weight) * mask
        self.q = weight * mask
        if cp.MOSEK not in cp.installed_solvers():
            raise RuntimeError("Install MOSEK with a valid license for terminal LMI design.")
        self.margin = LMI_MARGIN
        self.cache = {}

    def _build(self, has_room):
        cp = self.cp
        n = self.n
        s = cp.Variable((n, n), symmetric=True)
        gamma = cp.Variable()
        par = {k: cp.Parameter((n, n)) for k in ("ak", "floor")}
        par["lq"] = cp.Parameter((n, n))
        par["k"] = cp.Parameter((1, n))
        par["e"] = cp.Parameter((n, 1))
        e = par["e"]
        one, zz, z1 = np.ones((1, 1)), np.zeros((n, n)), np.zeros((n, 1))
        zq = np.zeros((n, 1))
        constraints = [s >> par["floor"], cp.bmat([[one, e.T], [e, s]]) >> 0]
        if has_room:
            dy = cp.Variable((1, n))
            par.update(b=cp.Parameter((n, 1)), ratio=cp.Parameter(),
                       ratio_k=cp.Parameter((1, n)))
            y = dy + par["k"] @ s
            transition = par["ak"] @ s + par["b"] @ dy
            h = par["ratio"] * dy + par["ratio_k"] @ s
            constraints.append(cp.bmat([[one, h], [h.T, s]]) >> 0)
        else:
            # At saturation the input gain E + F must vanish.
            dy = None
            y = par["k"] @ s
            transition = par["ak"] @ s
        ls = par["lq"] @ s
        par["min_gamma"] = cp.Parameter()
        decay = cp.bmat([
            [s, transition.T, ls.T, y.T],
            [transition, s, zz, z1],
            [ls, zz.T, gamma * np.eye(n), zq],
            [y, z1.T, zq.T, cp.reshape(gamma, (1, 1), order="F")],
        ])
        constraints.extend([gamma >= par["min_gamma"], decay >> 0])
        problem = cp.Problem(cp.Minimize(gamma), constraints)
        return problem, par, s, gamma, dy

    def solve(self, a, b, e, ur):
        from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

        cp = self.cp
        eye = np.eye(self.n)
        select = eye[-1:]
        room = min(UMAX - ur, ur - UMIN)
        has_room = room > 0
        if not has_room and np.max(np.abs(np.linalg.eigvals(a - b @ select))) >= 1:
            return None, "no_headroom_unstable_A"
        if has_room not in self.cache:
            self.cache[has_room] = self._build(has_room)
        problem, par, s_var, gamma_var, dy = self.cache[has_room]
        seed = self.q + self.margin * eye
        try:
            scale_p = (solve_discrete_are(a, b, seed, np.array([[R]])) if has_room
                       else solve_discrete_lyapunov((a - b @ select).T, seed + R * select.T @ select))
            scale_p = symmetric(scale_p)
            if np.all(np.isfinite(scale_p)) and np.linalg.eigvalsh(scale_p)[0] > 0:
                seed = scale_p
        except np.linalg.LinAlgError:
            pass
        scale = max(e @ seed @ e, self.margin * np.linalg.norm(seed, 2), self.margin)
        inv_t = np.linalg.cholesky(seed).T / np.sqrt(scale)
        t = np.linalg.inv(inv_t)
        su = np.sqrt(scale / R)
        a_s, b_s = inv_t @ a @ t, (inv_t @ b) * su
        e_s = (inv_t @ e)[:, None]
        ks = -(select @ t) / su
        if has_room:
            k0 = -np.linalg.solve(R + b.T @ seed @ b, b.T @ seed @ a)
            ks = (k0 @ t) / su
            par["b"].value = b_s
            par["ratio"].value = su / room
            par["ratio_k"].value = (ks * su + select @ t) / room
        par["k"].value = ks
        par["ak"].value = a_s + b_s @ ks
        par["e"].value = e_s
        par["lq"].value = self.root_q @ t / np.sqrt(scale)
        par["floor"].value = self.margin * (inv_t @ inv_t.T)
        par["min_gamma"].value = self.margin / scale
        params = {"MSK_IPAR_NUM_THREADS": 1,
                  "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-8,
                  "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-8,
                  "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-8}
        try:
            problem.solve(solver=cp.MOSEK, enforce_dpp=True, mosek_params=params,
                          accept_unknown=True)
        except cp.error.SolverError as exc:
            return None, f"solver_error: {exc}"
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return None, problem.status
        if s_var.value is None or gamma_var.value is None or (has_room and dy.value is None):
            return None, "missing_solution"

        s = symmetric(s_var.value)
        g = float(gamma_var.value)
        if (not np.isfinite(g) or g <= 0 or not np.isfinite(s).all()
                or np.linalg.eigvalsh(s)[0] <= 0 or np.linalg.cond(s) > 1e12):
            return None, "invalid_ellipsoid"
        p = symmetric(scale * g * (inv_t.T @ np.linalg.solve(s, inv_t)))
        f = su * ((np.linalg.solve(s, dy.value.T).T + ks) @ inv_t) if has_room else -select
        if not np.isfinite(f).all() or not np.isfinite(p).all() or np.linalg.eigvalsh(p)[0] <= 0:
            return None, "invalid_P_or_F"
        # Check decay, containment and pump bounds before accepting.
        acl = a + b @ f
        nxt = acl.T @ p @ acl
        res = symmetric(p - nxt - self.q - R * f.T @ f)
        denom = max(1.0, np.linalg.norm(p, 2), np.linalg.norm(nxt, 2),
                    np.linalg.norm(self.q, 2), R * np.linalg.norm(f)**2)
        decay = np.linalg.eigvalsh(res)[0] / denom
        state = np.linalg.eigvalsh(np.block([[np.ones((1, 1)), e_s.T], [e_s, s]]))[0]
        gain = (select + f) @ t
        worst = np.sqrt(max(0.0, (gain @ s @ gain.T).item()))
        if decay < -1e-6:
            return None, "decay_residual"
        if state < -1e-6 * max(1.0, np.linalg.norm(s, 2)):
            return None, "state_residual"
        if worst > room + 1e-6 * max(1.0, room):
            return None, "input_residual"
        status = "accepted_inaccurate" if problem.status == cp.OPTIMAL_INACCURATE else "accepted"
        return (p, f, scale * g, decay, worst), status


def prediction_matrices(a, b, horizon=MPC_HORIZON):
    """Stack predictions for the absolute input sequence U."""
    nz = a.shape[0]
    phi = np.empty((nz * horizon, nz))
    g = np.zeros((nz * horizon, horizon))
    power = np.eye(nz)
    for h in range(horizon):
        g[h * nz:(h + 1) * nz, 0] = (power @ b).ravel()
        power = a @ power
        phi[h * nz:(h + 1) * nz] = power
    for j in range(1, horizon):
        g[j * nz:, j] = g[:-j * nz, 0]
    return phi, g


class RecursiveFit:
    """RLS updates for Eqs. (38) and (40)."""

    def __init__(self, rows, cols, scale):
        self.k = np.zeros((rows, cols))
        self.cov = scale * np.eye(cols)

    def update(self, x, y):
        px = self.cov @ x
        gain = px / (1 + x @ px)
        self.k += np.outer(y - self.k @ x, gain)
        self.cov = symmetric(self.cov - np.outer(gain, px))
        return self.k.copy()


def model_reference(a, b, cy, target):
    """Fit a steady pair using the downstream target and input bounds."""
    nz = a.shape[0]
    mat = np.block([[np.eye(nz) - a, -b], [cy, np.zeros((1, 1))]])
    design = np.vstack((mat, 1e-5 * np.eye(nz + 1)))
    rhs = np.r_[np.zeros(nz), target, np.zeros(nz + 1)]
    pair = np.linalg.lstsq(design, rhs, rcond=None)[0]
    ur = np.clip(pair[-1], UMIN, UMAX)
    if ur != pair[-1]:
        pair[:-1] = np.linalg.lstsq(design[:, :-1], rhs - design[:, -1] * ur, rcond=None)[0]
    return pair[:-1], ur


def bounded_plan(lhs, rhs, *, qp_log=None):
    from scipy.optimize import lsq_linear

    result = lsq_linear(lhs, rhs, bounds=(UMIN, UMAX), method="bvls", tol=1e-12)
    # Early plans can require extra active-set iterations.
    if result.status == 0:
        result = lsq_linear(lhs, rhs, bounds=(UMIN, UMAX), method="bvls", tol=1e-12,
                            max_iter=10 * lhs.shape[1])
    # BVLS can reach its iteration limit with a feasible plan.
    if not result.success and result.status != 0:
        raise RuntimeError(f"QP failed: {result.message}")
    plan = result.x
    if (np.shape(plan) != (lhs.shape[1],) or not np.isfinite(plan).all()
            or plan.min() < UMIN - 1e-6 or plan.max() > UMAX + 1e-6):
        raise RuntimeError(f"Invalid MPC input sequence: {result.message}")
    if qp_log is not None:
        qp_log.append("solved" if result.success else "iteration_limit_feasible")
    return plan


def mpc_plan(a, b, cy, z, zr, yr, previous_u, solution, horizon, *, qp_log=None):
    """Optimize the bounded sequence of absolute inputs."""
    nz = a.shape[0]
    phi, g = prediction_matrices(a, b, horizon)
    free = phi @ z - np.tile(zr, horizon)
    offset_y = cy @ zr - yr
    output_g = cy @ g.reshape(horizon, nz, horizon)
    output_free = free.reshape(horizon, nz) @ cy.T + offset_y
    qroot = np.linalg.cholesky(Q).T
    left = [(qroot @ output_g[:-1]).reshape(-1, horizon)]
    right = [-(output_free[:-1] @ qroot.T).reshape(-1)]

    # Project the lifted weight onto the tracked outputs.
    weight = Q if solution is None else symmetric(cy @ solution[0][:nz, :nz] @ cy.T)
    vals, vecs = np.linalg.eigh(weight)
    root = np.sqrt(np.maximum(vals, 0))[:, None] * vecs.T
    left.append(root @ output_g[-1])
    right.append(-root @ output_free[-1])
    # The first increment uses the last applied input.
    diff = np.eye(horizon) - np.eye(horizon, k=-1)
    left.append(np.sqrt(R) * diff)
    right.append(np.sqrt(R) * np.r_[previous_u, np.zeros(horizon - 1)])
    lhs, rhs = np.vstack(left), np.concatenate(right)
    plan = bounded_plan(lhs, rhs, qp_log=qp_log)
    e_n = free[-nz:] + g[-nz:] @ plan
    et = cy @ e_n + offset_y
    return plan, e_n, np.linalg.norm(lhs @ plan - rhs)**2, weight, et @ weight @ et


@torch.inference_mode()
def track(net, abc, args):
    """Apply the first MPC input and update the model from the measured transition."""
    n, nz = args.steps, net.nz
    x0, yr = map(np.asarray, CASES[args.target])
    lmi = TerminalLMI(args.lmi_weight, nz) if args.warmup < n else None
    q_lmi = np.diag([args.lmi_weight] * nz + [0.])
    ab_fit = RecursiveFit(nz, nz + 1, RLS_AB_COV)
    c_fit = RecursiveFit(2, nz, RLS_C_COV)
    a, b, c = abc

    def lift(x):
        return net.lift(torch.as_tensor(x, dtype=DTYPE)).numpy()

    x = np.empty((n + 1, 2))
    z = np.empty((n + 1, nz))
    x[0], z[0] = x0, lift(x0)
    nd = nz + 1
    traces = {
        "X": x, "Z": z, "Reference": yr, "Q": Q, "R": R, "Qlmi": q_lmi,
        "Mode": "Original", "SampleTime": TS, "SwitchAfter": SWITCH,
        "UrSource": "online", "UseTrueUr": np.zeros(n, dtype=bool),
        "A": np.empty((n, nz, nz)), "B": np.empty((n, nz, 1)), "C": np.empty((n, 2, nz)),
        "LmiP": np.full((n, nd, nd), np.nan), "F": np.full((n, 1, nd), np.nan),
        "PlannedInput": np.empty((n, args.mpc_horizon)), "TerminalError": np.empty((n, nz)),
        "LmiAccepted": np.zeros(n, dtype=bool), "LmiStatus": np.empty(n, dtype="U160"),
        "TerminalDecayPassed": np.zeros(n, dtype=bool),
        "ZReference": np.empty((n, nz)), "InitialInput": 0.0,
        "OutputTerminalWeight": np.empty((n, len(yr), len(yr))),
        "TerminalFeedbackIncrement": np.full(n, np.nan),
        "InputPenalty": "DeltaU", "DownstreamOutput": True,
    }
    for field in ("U", "UReference", "TargetOutputResidual", "RawEquilibriumResidual",
                  "MpcCost", "TerminalCost", "Gamma", "TerminalDecayGap", "TerminalFeedbackInput",
                  "RelativeDecayResidual", "WorstInputDeviation", "SolveSeconds"):
        traces[field] = np.full(n, np.nan)

    # The plant equilibrium is logged only for comparison.
    traces["TrueUr"] = np.where(np.arange(n) >= SWITCH, true_equilibrium_input(args.target, True),
                                true_equilibrium_input(args.target, False))
    qp_log = []
    for k in range(n):
        start = perf_counter()
        previous_u = traces["U"][k - 1] if k else traces["InitialInput"]
        cy = c[1:2]
        zr, ur = model_reference(a, b, cy, yr)
        traces["ZReference"][k] = zr
        drift = a @ zr + b[:, 0] * ur - zr
        traces["A"][k], traces["B"][k], traces["C"][k] = a, b, c
        traces["UReference"][k] = ur
        traces["RawEquilibriumResidual"][k] = np.linalg.norm(drift)
        traces["TargetOutputResidual"][k] = np.linalg.norm(cy @ zr - yr)

        solution, status = None, "warmup"
        if k >= args.warmup:
            ad, bd = increment_model(a, b)
            xi = np.r_[z[k] - zr, previous_u - ur]
            solution, status = lmi.solve(ad, bd, xi, ur)
        traces["LmiStatus"][k] = status
        traces["LmiAccepted"][k] = solution is not None
        if solution is not None:
            p, f, gamma, decay, worst = solution
            traces["LmiP"][k], traces["F"][k] = p, f
            traces["Gamma"][k] = gamma
            traces["RelativeDecayResidual"][k] = decay
            traces["WorstInputDeviation"][k] = worst
        plan, e_n, cost, wt, terminal_cost = mpc_plan(
            a, b, cy, z[k], zr, yr, previous_u, solution, args.mpc_horizon, qp_log=qp_log)
        traces["OutputTerminalWeight"][k] = wt
        traces["MpcCost"][k], traces["TerminalError"][k] = cost, e_n
        traces["PlannedInput"][k], traces["TerminalCost"][k] = plan, terminal_cost

        if solution is not None:
            # Check terminal decay with the model held fixed.
            move = (f @ np.r_[e_n, plan[-1] - ur]).item()
            traces["TerminalFeedbackIncrement"][k] = move
            feedback = plan[-1] + move
            e_next = a @ e_n + b[:, 0] * (feedback - ur) + drift
            output_error = cy @ e_n + (cy @ zr - yr)
            next_output = cy @ (e_next + zr) - yr
            v_next = next_output @ wt @ next_output
            stage = output_error @ Q @ output_error + R * move**2
            gap = v_next - terminal_cost + stage
            traces["TerminalFeedbackInput"][k] = feedback
            traces["TerminalDecayGap"][k] = gap
            traces["TerminalDecayPassed"][k] = gap <= 1e-10 * max(1, v_next, terminal_cost, stage)

        u = plan[0]
        traces["U"][k] = u
        x[k + 1] = plant_step(x[k], u, changed=k >= SWITCH)
        if not np.isfinite(x[k + 1]).all():
            raise FloatingPointError(f"Plant diverged at step {k+1}")
        z[k + 1] = lift(x[k + 1])
        ab = ab_fit.update(np.r_[z[k], u], z[k + 1])
        a, b = ab[:, :nz], ab[:, nz:]
        c = c_fit.update(z[k], x[k])
        traces["SolveSeconds"][k] = perf_counter() - start
        if (k + 1) % 100 == 0 or k == n - 1 or k == 0:
            report = f"LMI {status.split(':')[0]}" if args.warmup < n else "Fixed Q"
            print(f"k={k+1:4d}  y={x[k+1, 1]: .7f}  u={u: .5f}  ur={ur: .5f}  {report}")

    traces["QpStatus"] = np.asarray(qp_log)
    traces["EstimatedUr"] = traces["UReference"]
    traces["PredictionEquilibriumResidual"] = traces["RawEquilibriumResidual"]
    traces["DeltaU"] = np.diff(traces["U"], prepend=0.0)
    traces["LiftTrackingError"] = np.linalg.norm(z[1:] - traces["ZReference"], axis=1)
    previous = np.r_[traces["InitialInput"], traces["U"][:-1]]
    traces["PreviousInput"] = previous
    traces["PlannedDeltaU"] = np.diff(traces["PlannedInput"], axis=1, prepend=previous[:, None])
    traces["InputIncrementCost"] = R * np.sum(traces["PlannedDeltaU"]**2, axis=1)
    return traces


def lmi_accepted_from_step(accepted):
    """First 1-based move in the final sequence of accepted designs."""
    if not len(accepted) or not accepted[-1]:
        return None
    gaps = np.flatnonzero(~accepted)
    return int(gaps[-1]) + 2 if gaps.size else 1


def tracking_metrics(t):
    qp_states, qp_counts = np.unique(t.get("QpStatus", []), return_counts=True)
    err = t["X"][1:, 1] - t["Reference"][0]
    accepted = t["LmiAccepted"]
    feedback = t["TerminalFeedbackInput"][accepted]
    metrics = {
        "CompletedSteps": len(err),
        "QpStatusCounts": dict(zip(qp_states.tolist(), qp_counts.tolist())),
        "TrueUrSteps": int(t["UseTrueUr"].sum()),
        "FinalUReference": float(t["UReference"][-1]),
        "FinalEstimatedUr": float(t["EstimatedUr"][-1]),
        "FinalTrueUr": float(t["TrueUr"][-1]),
        "FinalLevelError": float(abs(err[-1])),
        "TailLevelRMSE": float(np.sqrt(np.mean(err[-100:]**2))),
        "FinalLiftTrackingError": float(t["LiftTrackingError"][-1]),
        "FinalTargetOutputResidual": float(t["TargetOutputResidual"][-1]),
        "MaximumAbsoluteInput": float(np.abs(t["PlannedInput"]).max()),
        "MaximumAbsoluteInputIncrement": float(np.abs(t["DeltaU"]).max()),
        "TailMeanAbsDeltaU": float(np.abs(t["DeltaU"][-100:]).mean()),
        "LmiAcceptedFromStep": lmi_accepted_from_step(accepted),
        "TerminalDecayPassed": int(t["TerminalDecayPassed"].sum()),
        "TerminalFeedbackFeasible": int(np.count_nonzero(
            (feedback >= UMIN - 1e-6) & (feedback <= UMAX + 1e-6))),
    }
    return metrics


def full_tracking_figure(t):
    import matplotlib.pyplot as plt

    x, u = np.asarray(t["X"]), np.asarray(t["U"]).reshape(-1)
    n = len(u)
    if x.shape != (n + 1, 2) or n == 0:
        raise ValueError("Expected N+1 two-dimensional states and N applied inputs.")
    dt = float(t.get("SampleTime", TS))
    switch = int(t.get("SwitchAfter", SWITCH))
    time = np.arange(n + 1) * dt
    xr = np.asarray(t["Reference"]).ravel()
    targets = (None, xr[0])
    labels = ("Upstream level  $x_1$", "Downstream level  $x_2$", "Control input  $u$")
    ink, teal, orange, slate = "#163047", "#006D77", "#C55530", "#596F83"

    with plt.rc_context({"path.simplify": False, "font.size": 10, "legend.frameon": False}):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11.5, 7.3))
        fig.subplots_adjust(left=0.085, right=0.97, bottom=0.095, top=0.83, hspace=0.46)
        fig.text(0.085, 0.95, "Cascaded tanks   /   Full closed-loop trajectories",
                 fontsize=16, weight="bold", color=ink, va="center")
        fig.text(0.97, 0.95, f"{t['Mode']}   ·   {n:,} steps", ha="right", va="center", color=slate)
        for i, ax in enumerate(axes):
            ax.set_title(labels[i], loc="left", pad=7, color=ink, weight="bold", fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#C1CFD7")
            ax.tick_params(colors=slate)
            ax.grid(axis="y", color="#DFE8EC", lw=0.8)
            ax.set_axisbelow(True)
            if i < 2:
                state, = ax.plot(time, x[:, i], color=teal, lw=1.55, label="State")
                if targets[i] is not None:
                    ref = ax.axhline(targets[i], color=orange, lw=1.25, ls=(0, (5, 5)), label="Reference")
            else:
                control = ax.stairs(u, time, baseline=None, color="#365FA0", lw=1.1, label="Applied input")
                uref = ax.stairs(t["UReference"], time, baseline=None, color=orange, lw=1.15,
                                 ls="--", label=r"Estimated $u_r$")
            if 0 < switch < n:
                change = ax.axvline(time[switch], ls=":", color=slate, lw=1.2, label="Parameter change")
            ax.margins(y=0.12)
        handles = [state, ref, control, uref]
        if 0 < switch < n:
            handles.append(change)
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.078, 0.902),
                   ncol=len(handles), labelcolor=ink, handlelength=2.5)
        axes[-1].set_xlim(0, time[-1])
        axes[-1].set_xlabel("Sample", color=slate, labelpad=7)
        ticks = np.linspace(0, n, min(7, n + 1)).round().astype(int)
        axes[-1].set_xticks(time[ticks], [f"{time[k]:g}" for k in ticks])
    return fig


def save_plots(out, pred, history, epoch, traces, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, coral, gray = "#006D77", "#CC5B31", "#5A6879"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#B7C7CA", "axes.labelcolor": gray,
                         "xtick.color": gray, "ytick.color": gray,
                         "legend.frameon": False, "font.size": 10, "lines.linewidth": 1.8})

    def decorate(ax, title, xlabel, ylabel):
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=10)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", color="#E1E9EB", linewidth=0.8)
        ax.set_axisbelow(True)

    def save(fig, name):
        fig.savefig(out / name, dpi=160, bbox_inches="tight")
        if not show:
            plt.close(fig)

    x0, plant, forecast = pred["plot_x0"], pred["plot_true"], pred["plot_decoded"]
    horizons = pred["plot_horizons"]
    ids = np.arange(1, len(x0) + 1)
    horizon = len(pred["rmse"])
    h = np.arange(1, horizon + 1)
    ticks = np.unique(np.rint(np.linspace(1, horizon, min(10, horizon))).astype(int))
    mark = max(1, horizon // 20)
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f"{SYSTEM.upper()}   /   Open-loop prediction   /   z = E(x)",
                 fontsize=18, weight="bold", y=0.985)
    top = fig.add_gridspec(1, 2, left=.065, right=.985, bottom=.682, top=.889, wspace=.22)
    ax = fig.add_subplot(top[0])
    ax.semilogy(history[:, 0], history[:, -1], "o-", color=blue, markersize=3)
    ax.scatter(epoch, history[epoch - 1, -1], color=coral, label=f"Selected epoch {epoch}", zorder=3)
    decorate(ax, "Training validation   /   z = E(x)", "Epoch", "RMSE")
    ax.legend()
    ax = fig.add_subplot(top[1])
    for j, color in enumerate((blue, coral)):
        ax.plot(h, pred["rmse"][:, j], "o-", color=color, markersize=4, markevery=mark, label=f"$x_{j+1}$")
    decorate(ax, f"Independent test  /  {len(pred['true']):,} windows", "Forecast step", "RMSE")
    ax.set_xticks(ticks)
    ax.legend()

    fig.text(.065, .575, f"Decoder forecasts for {len(ids)} initial conditions", fontsize=14, weight="bold")
    grid = fig.add_gridspec(2, len(horizons), left=.065, right=.985, bottom=.073, top=.508,
                            wspace=.22, hspace=.51)
    for j in range(2):
        endpoints = np.stack((plant, forecast))[:, :, horizons - 1, j]
        margin = .1 * max(np.ptp(endpoints), .01)
        for col, steps in enumerate(horizons):
            ax = fig.add_subplot(grid[j, col])
            real, estimated = endpoints[:, :, col]
            ax.vlines(ids, real, estimated, color="#8998A6", lw=1.2)
            ax.scatter(ids, real, s=22, color=blue, label="Plant")
            ax.scatter(ids, estimated, s=58, facecolors="none", edgecolors=coral, lw=1.5, label="Forecast")
            error = pred["plot_rmse"][steps - 1, j]
            decorate(ax, f"$x_{j+1}$   /   Step {steps}", "Initial condition" if j else "", f"$x_{j+1}$")
            ax.text(1, 1.07, f"RMSE  {error:.4f}", transform=ax.transAxes, ha="right", color=gray)
            ax.set(xticks=ids, xlim=(.35, len(ids) + .65), ylim=(endpoints.min() - margin, endpoints.max() + margin))
            ax.tick_params(axis="x", labelsize=8, length=2)
    fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.99, .58), ncol=2)
    save(fig, "prediction.png")

    from matplotlib.ticker import MaxNLocator
    cols = min(5, len(ids))
    rows = (len(ids) + cols - 1) // cols
    for steps in horizons:
        fig = plt.figure(figsize=(3.35 * cols, 3.25 * rows + 1.25))
        fig.text(.055, .96, f"{SYSTEM.upper()}   /   {steps}-step open-loop prediction   /   z = E(x)",
                 weight="bold", fontsize=17)
        e1, e2 = pred["plot_rmse"][steps - 1]
        scores = (f"{len(ids)} initial conditions    /    Step {steps} RMSE    /    "
                  f"Decoder    $x_1$  {e1:.4f}    $x_2$  {e2:.4f}")
        fig.text(.055, .932, scores, color=gray, fontsize=11)
        grid = fig.add_gridspec(rows, cols, left=.055, right=.985, top=.885, bottom=.056,
                                wspace=.32, hspace=.44)
        t = np.arange(steps + 1)
        for i, initial in enumerate(x0):
            pair = grid[i].subgridspec(2, 1, hspace=.18)
            for j in range(2):
                ax = fig.add_subplot(pair[j])
                ax.plot(t, np.r_[initial[j], plant[i, :steps, j]], color=blue, lw=2, label="Plant")
                ax.plot(t, np.r_[initial[j], forecast[i, :steps, j]], "--", color=coral, lw=1.65,
                        dashes=(4, 2), label="Decoder")
                ax.set_xlim(0, steps)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
                ax.tick_params(labelsize=8, length=2, labelbottom=bool(j))
                ax.grid(axis="y", color="#E1E9EB", linewidth=.7)
                ax.set_axisbelow(True)
                if i % cols == 0:
                    ax.set_ylabel(f"$x_{j+1}$", fontsize=11)
                if j == 0:
                    ax.set_title(f"{i+1:02d}    $x(0)$ = ({initial[0]:.2f}, {initial[1]:.2f})",
                                 fontsize=10, weight="bold", loc="left", pad=8)
        fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.985, .965),
                   ncol=2, fontsize=11, handlelength=3)
        fig.supxlabel("Forecast step", fontsize=11, color=gray, y=.012)
        save(fig, f"prediction_{steps}.png")

    if traces is not None:
        t = traces
        time = np.arange(len(t["X"])) * TS
        early_end = min(300.0, time[-1])
        fig, grid = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
        fig.suptitle(f"Cascaded tanks   /   Online MPC   /   {t['Mode']}   /   {t['InputPenalty']}", fontsize=16, weight="bold")
        xr = t["Reference"]
        ax = grid[0, 0]
        ax.plot(time, t["X"][:, 1], color=blue, label="Downstream level")
        ax.axhline(xr[0], ls="--", color=coral, label="Target")
        decorate(ax, "Downstream tank", "Sample", "$x_2$")
        ax.legend(loc="lower right")
        ax = grid[0, 1]
        ax.semilogy(time, np.maximum(abs(t["X"][:, 1] - xr[0]), 1e-14), color=blue)
        decorate(ax, "Absolute tracking error", "Sample", "$|x_2 - 1|$")
        ax = grid[1, 0]
        ax.stairs(t["U"], time, color=blue, baseline=None, label="Applied input")
        mask = (~t["LmiAccepted"]) & (t["LmiStatus"] != "warmup")
        if np.any(mask):
            ax.scatter(time[:-1][mask], t["U"][mask], s=11, color=coral, label="Q fallback", zorder=3)
        ax.set_ylim(UMIN - 0.12*(UMAX-UMIN), UMAX + 0.12*(UMAX-UMIN))
        decorate(ax, "Input over the full simulation", "Sample", "$u$")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, fontsize=8.5)
        ax = grid[1, 1]
        ax.plot(time, t["X"][:, 0], color=blue)
        decorate(ax, "Upstream tank", "Sample", "$x_1$")
        for row in grid:
            for j, ax in enumerate(row):
                end = early_end if ax is grid[0, 0] else time[-1]
                ax.set_xlim(0, end)
                if SWITCH * TS < end:
                    ax.axvline(SWITCH * TS, lw=1.2, ls=":", color=gray)
        save(fig, "tracking.png")
        save(full_tracking_figure(t), "tracking_full.png")
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, choices=list(CASES), default=TARGET)
    parser.add_argument("--steps", type=int, default=STEPS, help="Use 0 for prediction only.")
    parser.add_argument("--mode", choices=["Original"], default="Original", help=argparse.SUPPRESS)
    parser.add_argument("--terminal", choices=["LMI", "Q"], default=TERMINAL)
    parser.add_argument("--warmup", type=int, help="Initial steps with Q before the LMI.")
    parser.add_argument("--lmi-weight", type=float, default=Q_LMI_WEIGHT)
    parser.add_argument("--tank-dim", type=int, choices=[6, 10], default=NZ)
    parser.add_argument("--mpc-horizon", type=int, default=MPC_HORIZON)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="Load weights and skip training.")
    parser.add_argument("--train-horizon", type=int, help=f"Training horizon, default {H}")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=DEVICE)
    parser.add_argument("--out", type=Path, help="Timestamped by default.")
    parser.add_argument("--no-show", action="store_true", help="Save figures without displaying them.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.terminal not in ("Q", "LMI"):
        parser.error('Set TERMINAL to "LMI" or "Q".')
    if args.warmup is not None and (args.terminal != "LMI" or args.warmup < 0):
        parser.error("--warmup requires a nonnegative count with --terminal LMI.")
    if args.terminal == "Q":
        args.warmup = args.steps
    elif args.warmup is None:
        args.warmup = LMI_WARMUP
    if args.mpc_horizon < 1 or (args.train_horizon is not None and args.train_horizon < 1):
        parser.error("Prediction horizons must be positive.")
    if args.epochs < 1 or min(args.seed, args.steps, args.warmup) < 0:
        parser.error("Use positive epochs and nonnegative seed, steps and warmup.")
    weights = [Q_WEIGHT, R, LMI_MARGIN, args.lmi_weight]
    if not np.isfinite(weights).all() or min(weights) <= 0:
        parser.error("Weights and LMI margin must be positive and finite.")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Cannot find {args.checkpoint}")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, try --device cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = Path(__file__).resolve().parent / "tank_python_runs"
    out = args.out or base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Please choose an empty output directory: {out}")
    print(f"Output directory {out.resolve()}")
    net, abc, pred, history, epoch = load_and_test(args, out, device)
    summary = {
        "Mode": args.mode, "Terminal": args.terminal, "SkipLmi": args.terminal == "Q",
        "InitialState": CASES[args.target][0], "Reference": CASES[args.target][1],
        "Device": device, "UrSource": "online", "LmiFallback": "Q",
        "SelectedEpoch": int(epoch), "InputPenalty": "DeltaU", "InitialInput": 0.0,
        "LmiDimension": net.nz + 1, "LmiStageWeight": "diag(weight * I, 0)",
        "PumpIncrementLimit": None,
        "System": SYSTEM, "LiftDimension": net.nz, "TrainingTrajectories": N_TRAJ,
        "TestWindows": len(pred["true"]), "TrainHorizon": args.train_horizon,
        "PredictSteps": args.train_horizon,
        "MpcHorizon": args.mpc_horizon, "SampleTime": TS, "SwitchAfter": SWITCH,
        "PredictionRMSE": pred["rmse"].tolist(),
        "PredictionExamples": {"InitialConditions": len(pred["plot_x0"]),
                               "LinearRMSEByStep": {str(h): pred["plot_linear_rmse"][h - 1].tolist()
                                                    for h in PLOT_HORIZONS},
                               "RMSEByStep": {str(h): pred["plot_rmse"][h - 1].tolist()
                                              for h in PLOT_HORIZONS}},
        "LinearReadoutRMSE": pred["linear_rmse"].tolist(),
        "Solver": "MOSEK" if args.terminal == "LMI" else "none",
        "Warmup": args.warmup, "LmiStateWeight": args.lmi_weight,
    }
    traces = None
    if args.steps:
        terminal = "Q" if args.terminal == "Q" else f"LMI (MOSEK, warmup {args.warmup})"
        print(f"3. Tracking x2 = {args.target} with Original, terminal {terminal}")
        traces = track(net, abc, args)
        np.savez_compressed(out / "tracking.npz", **traces)
        summary["Tracking"] = tracking_metrics(traces)
        print(json.dumps(summary["Tracking"], indent=2))
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if not args.no_plots:
        save_plots(out, pred, history, epoch, traces, not args.no_show)


if __name__ == "__main__":
    main()
