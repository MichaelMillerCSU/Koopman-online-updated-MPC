"""Test the bundled models and both terminal weight settings."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

import run
from Duffing import duffing_kmae_mpc as duffing
from Tank import tank_kmae_mpc as tank
from VDP import vdp_kmae_mpc as vdp


def cli(*flags):
    with patch.object(sys, "argv", ["run.py", *flags]):
        return run.arguments()


def value(cmd, option):
    return cmd[cmd.index(option) + 1]


class ReproductionTests(unittest.TestCase):
    def test_checkpoints_match_training_records(self):
        for key in run.CASES:
            system, cfg = run.CASES[key][0], run.model_for(key)
            with self.subTest(system=system):
                path = run.CODE / system / cfg.filename
                model = torch.load(path, weights_only=True, map_location="cpu")
                self.assertEqual(model["system"], system.lower())
                self.assertEqual((model["seed"], len(model["history"]), model["epoch"], model["horizon"]),
                                 (cfg.seed, cfg.epochs, cfg.selected, cfg.train_horizon))
                self.assertFalse(model.get("include_x", False))
                widths = [2, 100, 100, cfg.dimension] if system == "Tank" else [2, 100, 100, 100, 8]
                expected = (1., 1., 1., 1e-6) if system == "Tank" else (1., 50., 50., 1e-6)
                self.assertEqual(tuple(model["alpha"]), expected)
                for section, layers in (("encoder", widths), ("decoder", widths[::-1])):
                    for j, (a, b) in enumerate(zip(layers, layers[1:])):
                        self.assertEqual(model["weights"][f"{section}.{2*j}.weight"].shape, (b, a))

    def test_original_settings_for_all_cases(self):
        args = cli()
        self.assertEqual(args.case, ["D1", "D2", "V1", "V2", "T1"])
        self.assertEqual(args.mode, "Original")
        self.assertFalse(hasattr(args, "solver"))
        self.assertEqual(cli("--mode", "Original"), args)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli("--mode", "other")
        for case in run.CASES:
            with self.subTest(case=case):
                cmd = run.command(case, args, Path("test"), {})
                system, target, steps = run.CASES[case]
                self.assertEqual(value(cmd, "--terminal"), "LMI")
                self.assertEqual(value(cmd, "--target"), target)
                self.assertEqual(int(value(cmd, "--steps")), steps)
                horizon = "20" if system == "Tank" else "10"
                self.assertEqual(value(cmd, "--train-horizon"), horizon)
                self.assertEqual(value(cmd, "--mpc-horizon"), horizon)
                if system == "Duffing":
                    self.assertEqual(value(cmd, "--warmup"), "99")
                    self.assertEqual(float(value(cmd, "--lmi-epsilon")), 100)
                else:
                    self.assertEqual(value(cmd, "--warmup"), "0")
                    self.assertEqual(float(value(cmd, "--lmi-weight")), 150 if system == "VDP" else 20)

    def test_targets_share_a_model(self):
        for first, second in [("D1", "D2"), ("V1", "V2")]:
            commands = [run.command(key, cli(), Path("test"), {}) for key in (first, second)]
            self.assertEqual(value(commands[0], "--checkpoint"), value(commands[1], "--checkpoint"))
            self.assertNotEqual(value(commands[0], "--target"), value(commands[1], "--target"))

    def test_renamed_checkpoint_is_rejected(self):
        with patch.object(Path, "read_bytes", return_value=b"different weights"):
            with self.assertRaisesRegex(SystemExit, "Unexpected checkpoint"):
                run.command("D1", cli(), Path("test"), {})

    def test_tank_dimensions_and_independent_training(self):
        big, small = run.model_for("T1"), run.model_for("T6")
        self.assertEqual((big.dimension, small.dimension), (10, 6))
        self.assertEqual((big.seed, big.epochs, big.warmup, big.lmi_weight),
                         (small.seed, small.epochs, small.warmup, small.lmi_weight))
        self.assertNotEqual(big.sha256, small.sha256)
        self.assertEqual(value(run.command("T1", cli(), Path("test"), {}), "--tank-dim"), "10")
        self.assertEqual(value(run.command("T6", cli(), Path("test"), {}), "--tank-dim"), "6")
        cmd = run.command("T6", cli("--train"), Path("test"), {big: Path("first.pt")})
        self.assertNotIn("--checkpoint", cmd)

    def test_fixed_terminal_cost(self):
        with patch.object(run, "TERMINAL", "Q"):
            self.assertEqual(cli().terminal, "Q")
            self.assertEqual(cli("--terminal", "LMI").terminal, "LMI")
        for case in run.CASES:
            cmd = run.command(case, cli("--terminal", "Q"), Path("test"), {})
            self.assertEqual(value(cmd, "--terminal"), "Q")
            self.assertNotIn("--warmup", cmd)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli("--terminal", "Q", "--warmup", "1")

    def test_tank_commands(self):
        for case, dimension in (("T1", "10"), ("T6", "6")):
            for warmup in ("0", "99", "1000", None):
                with self.subTest(case=case, warmup=warmup):
                    flags = ("--terminal", "Q") if warmup is None else ("--warmup", warmup)
                    args = cli("--case", case, *flags)
                    self.assertEqual(args.case, [case])
                    cmd = run.command(case, args, Path("test"), {})
                    self.assertEqual(value(cmd, "--tank-dim"), dimension)
                    self.assertEqual(value(cmd, "--terminal"), "Q" if warmup is None else "LMI")
                    if warmup is None:
                        self.assertNotIn("--warmup", cmd)
                    else:
                        self.assertEqual(value(cmd, "--warmup"), warmup)

    def test_only_warmup_changes(self):
        for case in ("T1", "T6", "D1", "V1"):
            base = run.command(case, cli(), Path("test"), {})
            other = run.command(case, cli("--warmup", "98"), Path("test"), {})
            base[base.index("--warmup")+1] = "98"
            self.assertEqual(other, base)

    def test_training_configuration(self):
        for case, (system, _, _) in run.CASES.items():
            cmd = run.command(case, cli("--train"), Path("test"), {})
            self.assertNotIn("--checkpoint", cmd)
            self.assertEqual(int(value(cmd, "--epochs")), run.model_for(case).epochs)
            self.assertEqual(int(value(cmd, "--seed")), run.model_for(case).seed)
            self.assertEqual(int(value(cmd, "--train-horizon")), run.model_for(case).train_horizon)
            self.assertEqual(int(value(cmd, "--mpc-horizon")), run.model_for(case).mpc_horizon)

    def test_first_move_of_final_accepted_sequence(self):
        examples = [([], None), ([False, False], None), ([True, True], 1),
                    ([False, True, True], 2), ([True, False, True, True], 3),
                    ([True, False], None), ([False, False, True], 3)]
        for mod in (duffing, vdp, tank):
            for mask, expected in examples:
                with self.subTest(system=mod.SYSTEM, mask=mask):
                    self.assertEqual(mod.lmi_accepted_from_step(np.array(mask, dtype=bool)), expected)

    def test_inaccurate_solution_needs_valid_residuals(self):
        import cvxpy as cp

        for mod in (duffing, vdp, tank):
            with self.subTest(system=mod.SYSTEM):
                a, b = np.array([[0.6]]), np.array([[0.3]])
                if mod is tank:
                    a, b = tank.increment_model(a, b)
                inputs = (a, b, np.full(len(a), 0.1), 0.0)
                if mod is duffing:
                    design = mod.TerminalLMI(nz=1)
                    inputs += (np.eye(1),)
                else:
                    design = mod.TerminalLMI(1.0, nz=1)
                expected, status = design.solve(*inputs)
                self.assertEqual(status, "accepted")

                # Replay the same primal solution with different solver statuses.
                _, params, s, gamma, dy = design.cache[True]
                replay = SimpleNamespace(solve=Mock(), status=cp.OPTIMAL_INACCURATE)
                design.cache[True] = (replay, params, s, gamma, dy)
                result, status = design.solve(*inputs)
                self.assertIs(replay.solve.call_args.kwargs["accept_unknown"], True)
                self.assertEqual(status, "accepted_inaccurate")
                np.testing.assert_allclose(result[0], expected[0])
                # A solver error must not reuse values from the previous move.
                with patch.object(replay, "solve", side_effect=cp.error.SolverError("failed")):
                    self.assertEqual(design.solve(*inputs), (None, "solver_error: failed"))
                for status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE, cp.UNBOUNDED):
                    replay.status = status
                    self.assertEqual(design.solve(*inputs), (None, status))
                replay.status = cp.OPTIMAL_INACCURATE
                gamma.value = 1e-10
                self.assertEqual(design.solve(*inputs), (None, "decay_residual"))
                gamma.value = None
                self.assertEqual(design.solve(*inputs), (None, "missing_solution"))

    def test_rejected_lmi_reproduces_q_with_online_updates(self):
        modules = {"Duffing": duffing, "VDP": vdp, "Tank": tank}
        for case, (system, target, _) in run.CASES.items():
            with self.subTest(case=case), redirect_stdout(StringIO()):
                mod, cfg = modules[system], run.model_for(case)
                ckpt = torch.load(run.CODE / system / cfg.filename, weights_only=True, map_location="cpu")
                net = mod.KMAE(cfg.dimension).double().eval()
                net.load_state_dict(ckpt["weights"])
                abc = tuple(ckpt[key].numpy() for key in ("A", "B", "C"))
                args = SimpleNamespace(steps=4, warmup=4, target=float(target),
                                       lmi_weight=cfg.lmi_weight, mpc_horizon=cfg.mpc_horizon)
                with patch.object(mod, "TerminalLMI") as design:
                    fixed = mod.track(net, abc, args)
                    design.assert_not_called()
                    args.warmup = 1
                    design.return_value.solve.return_value = (None, "rejected")
                    fallback = mod.track(net, abc, args)
                    self.assertEqual(design.return_value.solve.call_count, 3)
                self.assertIsNone(mod.tracking_metrics(fixed)["LmiAcceptedFromStep"])
                self.assertIsNone(mod.tracking_metrics(fallback)["LmiAcceptedFromStep"])
                self.assertTrue((fixed["LmiStatus"] == "warmup").all())
                np.testing.assert_array_equal(fallback["LmiStatus"], ["warmup"] + ["rejected"] * 3)
                self.assertEqual(fixed["InputPenalty"], "DeltaU" if mod is tank else "UminusUr")
                self.assertFalse(np.array_equal(fixed["A"][0], fixed["A"][-1]))
                self.assertLessEqual(np.abs(fixed["PlannedInput"]).max(), mod.UMAX + 1e-6)
                for key in ("X", "U", "PlannedInput", "A", "B", "C", "MpcCost"):
                    np.testing.assert_array_equal(fixed[key], fallback[key])


if __name__ == "__main__":
    unittest.main()
