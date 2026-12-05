import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))
MODULE_PATH = PYTHON_DIR / 'worker_op_bonsai_arm_compare.py'
SPEC = importlib.util.spec_from_file_location('bonsai_arm_compare', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ArmCompareTests(unittest.TestCase):
    def test_unpaired_episodes_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / 'a.json'
            b = Path(directory) / 'b.json'
            a.write_text(json.dumps({'candidates': [{'episode': 'a1', 'signal': 0.1}]}))
            b.write_text(json.dumps({'candidates': [{'episode': 'b1', 'signal': 0.2}]}))
            result = MODULE.compute(str(a), str(b), ['a1'], ['b1'], 10)
            self.assertEqual(result['status'], 'missing')
            self.assertEqual(result['gaps'], ['a1', 'b1'])


if __name__ == '__main__':
    unittest.main()
