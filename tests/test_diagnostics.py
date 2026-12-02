from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_lab.diagnostics import select_device


def test_gpu_request_rejects_cpu_build():
    torch = Mock(version=SimpleNamespace(hip=None))
    with pytest.raises(RuntimeError, match="has no HIP runtime"):
        select_device(torch, Namespace(device="gpu"))
    torch.device.assert_not_called()


def test_requested_amd_device_can_be_after_integrated_gpu():
    torch = Mock(version=SimpleNamespace(hip="7.2"))
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = 2
    torch.cuda.get_device_name.side_effect = ["AMD Radeon(TM) Graphics", "AMD Radeon RX 9060 XT"]
    args = Namespace(device="gpu", gpu_name="Radeon RX 9060 XT")
    assert select_device(torch, args) == torch.device.return_value
    torch.device.assert_called_once_with("cuda", 1)


def test_gpu_request_rejects_an_unexpected_adapter():
    torch = Mock(version=SimpleNamespace(hip="7.2"))
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = 1
    torch.cuda.get_device_name.return_value = "AMD Radeon(TM) Graphics"
    with pytest.raises(RuntimeError, match="Expected one GPU"):
        select_device(torch, Namespace(device="gpu", gpu_name="Radeon RX 9060 XT"))
    torch.device.assert_not_called()
