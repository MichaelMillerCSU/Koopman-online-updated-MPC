"""Recompute the Original MPC costs from saved input plans and models."""
import argparse
import json
from pathlib import Path

import numpy as np


def multiply(m, x):
    return np.einsum("tij,tj->ti", m, x)


def quadratic(x, weight):
    product = "ti,tij,tj->t" if weight.ndim == 3 else "ti,ij,tj->t"
    return np.einsum(product, x, weight, x)


def check_file(path):
    with np.load(path) as data:
        t = {key: data[key] for key in data.files}
    info = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
    system = info["System"]
    tank, vdp = system == "tank", system == "vdp"
    limit = {"vdp": 6, "duffing": 2, "tank": 8}[system]
    penalty = "DeltaU" if tank else "UminusUr"
    assert t["Mode"].item() == info["Mode"] == "Original"
    assert t["InputPenalty"].item() == info["InputPenalty"] == penalty
    assert info["UrSource"] == "online" and not t["UseTrueUr"].any()
    plans = t["PlannedInput"]
    n, horizon = plans.shape
    assert horizon == info["MpcHorizon"] and n == info["Tracking"]["CompletedSteps"]
    assert np.abs(plans).max() <= limit + 1e-6
    np.testing.assert_allclose(plans[:, 0], t["U"], atol=1e-9)
    ur = t["UReference"]
    np.testing.assert_allclose(ur, t["EstimatedUr"])

    accepted = t["LmiAccepted"]
    warmup = np.arange(n) < info["Warmup"]
    inaccurate = t["LmiStatus"] == "accepted_inaccurate"
    np.testing.assert_array_equal(accepted, (t["LmiStatus"] == "accepted") | inaccurate)
    np.testing.assert_array_equal(t["LmiStatus"] == "warmup", warmup)
    assert not accepted[warmup].any()
    if info["SkipLmi"]:
        assert warmup.all()
    if "LmiAcceptedFromStep" in info["Tracking"]:
        start = info["Tracking"]["LmiAcceptedFromStep"]
        if start is None:
            assert not accepted[-1]
        else:
            assert 1 <= start <= n and accepted[start - 1:].all()
            assert start == 1 or not accepted[start - 2]

    a, b = t["A"], t["B"][:, :, 0]
    z, zr = t["Z"][:-1], t["ZReference"]
    cy = t["C"][:, 1:2] if tank else t["C"]
    q, r = t["Q"], t["R"]
    weight = t["P"] if vdp else t["OutputTerminalWeight"]
    nz = a.shape[-1]
    nd = nz + int(tank)
    assert t["LmiP"].shape == (n, nd, nd) and t["F"].shape == (n, 1, nd)
    if tank:
        assert info["InitialInput"] == t["InitialInput"].item() == 0.
        assert info["LmiDimension"] == nd
        np.testing.assert_allclose(t["Qlmi"], np.diag([info["LmiStateWeight"]] * nz + [0.]))
        previous = np.r_[info["InitialInput"], t["U"][:-1]]
        du = np.diff(plans, axis=1, prepend=previous[:, None])
        np.testing.assert_allclose(t["PreviousInput"], previous)
        np.testing.assert_allclose(t["PlannedDeltaU"], du)
        np.testing.assert_allclose(t["DeltaU"], du[:, 0])
        np.testing.assert_allclose(previous[:, None] + np.cumsum(du, axis=1), plans, atol=1e-12)
        cost = r * np.sum(du**2, axis=1)
        np.testing.assert_allclose(cost, t["InputIncrementCost"], rtol=1e-12, atol=1e-14)
    else:
        if vdp:
            np.testing.assert_allclose(t["Qlmi"], info["LmiStateWeight"] * np.eye(nz))
        else:
            expected = cy.transpose(0, 2, 1) @ q @ cy + info["LmiEpsilon"] * np.eye(nz)
            np.testing.assert_allclose(t["Qlmi"], expected, rtol=1e-12, atol=1e-10)
        residual = zr - multiply(a, np.broadcast_to(zr, z.shape))
        dot, norm2 = (b * residual).sum(axis=1), (b * b).sum(axis=1)
        estimate = np.divide(dot, norm2, out=np.zeros_like(dot), where=norm2 > 0)
        np.testing.assert_allclose(ur, np.clip(estimate, -limit, limit), atol=1e-9)
        cost = r * np.sum((plans - ur[:, None])**2, axis=1)
        np.testing.assert_allclose(cost, t["InputTrackingCost"], rtol=1e-12, atol=1e-14)

    if accepted.any():
        expected = t["LmiP"][accepted]
        if not vdp:
            projection = cy[accepted]
            expected = projection @ expected[:, :nz, :nz] @ projection.transpose(0, 2, 1)
        np.testing.assert_allclose(weight[accepted], expected, atol=1e-6, rtol=1e-8)
    np.testing.assert_allclose(weight[~accepted] - q, 0, atol=1e-7)

    def error(state):
        return state - zr if vdp else multiply(cy, state) - t["Reference"]

    for i in range(horizon):
        z = multiply(a, z) + b * plans[:, i, None]
        if i < horizon - 1:
            cost += quadratic(error(z), q)
    terminal = quadratic(error(z), weight)
    cost += terminal
    np.testing.assert_allclose(z - zr, t["TerminalError"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(terminal, t["TerminalCost"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(cost, t["MpcCost"], rtol=1e-6, atol=1e-7)
    if accepted.any():
        xi = np.column_stack((z - zr, plans[:, -1] - ur)) if tank else z - zr
        move = multiply(t["F"], xi)[:, 0]
        if tank:
            np.testing.assert_allclose(move[accepted], t["TerminalFeedbackIncrement"][accepted],
                                       atol=1e-7, rtol=1e-6)
        tail = move + (plans[:, -1] if tank else ur)
        np.testing.assert_allclose(tail[accepted], t["TerminalFeedbackInput"][accepted],
                                   atol=1e-7, rtol=1e-6)
        next_error = error(multiply(a, z) + b * tail[:, None])
        gap = quadratic(next_error, weight) - terminal + quadratic(error(z), q) + r * move**2
        np.testing.assert_allclose(gap[accepted], t["TerminalDecayGap"][accepted], rtol=1e-6, atol=1e-6)
    discrepancy = np.max(np.abs(cost - t["MpcCost"]))
    print(f"{path.parent.name} passed {n} moves, max cost discrepancy {discrepancy:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracking", type=Path, nargs="+")
    for path in parser.parse_args().tracking:
        check_file(path)
