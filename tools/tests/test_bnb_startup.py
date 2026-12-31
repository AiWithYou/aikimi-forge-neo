"""Exercise the very first bitsandbytes import without relying on test order or CUDA."""

import os
import subprocess
import sys
import unittest
from importlib.abc import Loader
from importlib.util import find_spec, spec_from_loader
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class BnbStartupTests(unittest.TestCase):
    def test_first_use_in_nested_operations(self):
        result = subprocess.run(  # noqa: S603 - fixed local CPU probe in a fresh interpreter
            [sys.executable, "-B", "-m", "tools.tests.test_bnb_startup", "--cpu"],
            cwd=Path(__file__).resolve().parents[2],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONOPTIMIZE="0", PYTHONIOENCODING="utf-8"),
            capture_output=True,
            encoding="utf-8",
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(find_spec("bitsandbytes"), "bitsandbytes is not installed")
    def test_cpu_prequantized_weights(self):
        import torch

        from backend import operations
        from modules_forge.packages.huggingface_guess.detection import tensor_shape

        self.enterContext(patch.object(operations.dynamic_args, "ops", None))
        self.enterContext(torch.random.fork_rng(devices=[]))
        linear = torch.nn.Linear
        embedding = torch.nn.Embedding
        weight = torch.linspace(-1, 1, 16 * 64).reshape(16, 64)
        x = torch.linspace(-0.5, 0.5, 3 * 64).reshape(3, 64)
        with torch.inference_mode(), operations.using_forge_operations(dtype=torch.float64):
            for kind in ("nf4", "fp4"):
                with operations.using_forge_operations(device="cpu", dtype=torch.float32, bnb_dtype=kind):
                    layer = torch.nn.Linear(64, 16, bias=False)
                import bitsandbytes as bnb

                packed, stats = bnb.functional.quantize_4bit(weight, quant_type=kind, blocksize=64)
                state = {f"weight.{k}": v for k, v in stats.as_dict(packed=True).items()}
                state["weight"] = packed
                self.assertEqual(tensor_shape(state, "weight"), (16, 64))
                layer.load_state_dict(state, strict=True)
                self.assertEqual(layer.weight.quant_type, kind)
                expected = torch.nn.functional.linear(x, bnb.functional.dequantize_4bit(packed, quant_state=stats))
                torch.testing.assert_close(layer(x), expected)
        self.assertIn(embedding, bnb.nn.Embedding4bit.__bases__)
        self.assertIn(linear, bnb.nn.Linear4bit.__bases__)
        self.assertEqual(bnb.nn.Linear4bit(64, 16).weight.shape, (16, 64))


def check_first_use():
    import torch

    def layers():
        return torch.nn.Linear, torch.nn.Embedding, torch.nn.Conv2d

    native = layers()
    attempts = []
    failure = OSError("broken native library")

    class Bnb(Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "bitsandbytes":
                return spec_from_loader(fullname, self)

        def exec_module(self, module):
            attempts.append((layers(), torch.is_inference_mode_enabled()))
            sys.modules["bitsandbytes.functional"] = SimpleNamespace(dequantize_4bit=object())
            if len(attempts) == 1:
                raise failure
            state = SimpleNamespace(from_dict=lambda stats, device: SimpleNamespace(shape=(16, 64)))
            sys.modules["bitsandbytes.nn.modules"] = SimpleNamespace(Params4bit=torch.nn.Parameter, QuantState=state)

    sys.meta_path.insert(0, Bnb())
    from backend import memory_management, operations
    from modules_forge.packages.huggingface_guess.detection import tensor_shape

    with operations.using_forge_operations(bnb_dtype="gguf"):
        assert torch.nn.Linear is operations.ForgeOperationsGGUF.Linear
    assert not attempts, "Forge imported bitsandbytes during startup"
    assert memory_management.bnb_enabled()
    checks = unittest.TestCase()
    with patch.dict(sys.modules, {"bitsandbytes": None}), patch.object(operations.args, "bnb", True):
        assert not memory_management.bnb_enabled()
        with checks.assertRaisesRegex(RuntimeError, "--bnb"), operations.using_forge_operations(bnb_dtype="fp4"):
            checks.fail("missing package was selected")

    with torch.inference_mode(), operations.using_forge_operations(device="cpu", dtype=torch.float64):
        outer = layers()
        with operations.using_forge_operations():
            torch.nn.Linear = native[0]
        assert layers() == outer
        with checks.assertRaisesRegex(RuntimeError, "bitsandbytes.*broken native library") as raised:
            with operations.using_forge_operations(bnb_dtype="nf4"):
                checks.fail("broken package was selected")
        assert raised.exception.__cause__ is failure
        assert "bitsandbytes" not in sys.modules
        assert "backend.operations_bnb" not in sys.modules
        assert layers() == outer and torch.is_inference_mode_enabled()
        assert torch.nn.Linear(2, 3).weight.dtype is torch.float64

        # A prequantized checkpoint can require QuantState before the operation picker runs.
        packed = {"weight": torch.zeros(512, dtype=torch.uint8), "weight.quant_state.bitsandbytes__nf4": b"stats"}
        # A failed package import can leave its submodule cached but absent on the parent.
        with checks.assertRaisesRegex(RuntimeError, "bitsandbytes.*functional"):
            tensor_shape(packed, "weight")
        assert "backend.operations_bnb" not in sys.modules
        assert layers() == outer and torch.is_inference_mode_enabled()
        sys.modules["bitsandbytes"].functional = sys.modules["bitsandbytes.functional"]
        assert tensor_shape(packed, "weight") == (16, 64)
        assert layers() == outer and torch.is_inference_mode_enabled()
        from backend.operations import ForgeOperationsBNB4bits

        for kind in ("nf4", "fp4", "nf4"):
            with operations.using_forge_operations(device="cpu", dtype=torch.float32, bnb_dtype=kind):
                assert torch.nn.Linear is ForgeOperationsBNB4bits.Linear
                assert torch.nn.Linear(64, 16).quant_type == kind
            assert layers() == outer and torch.is_inference_mode_enabled()
    assert attempts == [(native, False), (native, False)]
    assert layers() == native and not torch.is_inference_mode_enabled()


if __name__ == "__main__":
    check_first_use()
