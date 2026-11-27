"""Budget an already resident model without charging its own CUDA storage twice."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from worker_model_cache import ModelCache


class BudgetTests(unittest.TestCase):
    @staticmethod
    def tensor(count, itemsize, address, storage_bytes):
        storage = SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: storage_bytes)
        return SimpleNamespace(device=torch.device("cuda:0"), layout=torch.strided,
                               dtype=torch.bfloat16 if itemsize == 2 else torch.float32,
                               numel=lambda: count, element_size=lambda: itemsize,
                               untyped_storage=lambda: storage)

    def test_measured_cuda_headroom_and_mixed_shared_storage(self):
        tensors = [self.tensor(600, 2, 8, 2000), self.tensor(400, 2, 8, 2000),
                   self.tensor(100, 4, 9, 400)]
        loaded = SimpleNamespace(model=SimpleNamespace(parameters=lambda: iter(tensors)),
                                 manifest={"n_params": 1100})
        with patch.dict("os.environ", {"ATLAS_MAX_MODEL_PARAMS": "", "ATLAS_DEVICE_BUDGET_SHARE": "0.85"}), \
                patch("torch.cuda.current_device", return_value=1), \
                patch("torch.cuda.mem_get_info", return_value=(1200, 4800)) as info:
            ModelCache.admit(loaded, "test")
            info.assert_called_once_with(0)
            loaded.model.buffers = lambda: iter([tensors[0]])
            ModelCache.admit(loaded, "shared buffer")
            loaded.model.buffers = lambda: iter([self.tensor(1800, 1, 10, 1800)])
            with self.assertRaises(ValueError):
                ModelCache.admit(loaded, "additional quantized buffer")
            del loaded.model.buffers
            info.return_value = (100, 4800)
            with self.assertRaises(ValueError):
                ModelCache.admit(loaded, "test")
