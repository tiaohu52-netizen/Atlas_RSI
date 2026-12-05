import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / 'worker_op_bonsai_protocol_design.py'
SPEC = importlib.util.spec_from_file_location('bonsai_protocol_design', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ProtocolDesignTests(unittest.TestCase):
    def test_two_chapters_are_missing_not_defaulted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'signals.json'
            path.write_text(json.dumps({'candidates': [
                {'episode': 'r1-ch1', 'signal': 0.1},
                {'episode': 'r2-ch1', 'signal': 0.2},
                {'episode': 'r1-ch2', 'signal': 0.3},
                {'episode': 'r2-ch2', 'signal': 0.4},
            ]}))
            def fail_if_called(*args, **kwargs):
                raise AssertionError('Atlas measurement must not run without enough chapters')
            MODULE._atlas_mean = fail_if_called
            result = MODULE.compute([str(path)], ['r1-ch1', 'r2-ch1', 'r1-ch2', 'r2-ch2'],
                                    None, [0.02], 0.8, 0.05, 4)
            self.assertEqual(result['status'], 'missing')
            self.assertNotIn('required_chapters', result)

    def test_no_signals_are_missing(self):
        result = MODULE.compute([], [], None, [0.02], 0.8, 0.05, 4)
        self.assertEqual(result['status'], 'missing')


if __name__ == '__main__':
    unittest.main()
