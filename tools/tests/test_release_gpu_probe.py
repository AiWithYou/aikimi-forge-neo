"""GPU非対応のPyTorchを、一般的なデバイス検出失敗と区別する。"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules import launch_utils
from tools.tests import test_launch_utils_environment


class ReleaseGpuProbeTests(unittest.TestCase):
    def test_unsupported_kernel_reports_the_pytorch_remedy(self):
        cuda = Mock()
        cuda.is_available.side_effect = RuntimeError("CUDA error: no kernel image is available for execution on the device")
        with (
            patch.object(
                launch_utils,
                "args",
                test_launch_utils_environment.PrepareEnvironmentTests._args(skip_torch_cuda_test=False),
            ),
            patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
        ):
            with self.assertRaisesRegex(SystemError, "manually install older version of PyTorch"):
                launch_utils.check_torch_gpu()
