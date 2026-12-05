import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / 'external' / 'executors' / 'prism_train.py'
SPEC = importlib.util.spec_from_file_location('prism_train', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PrismExecutorTests(unittest.TestCase):
    def test_fresh_adapter_metadata_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'base.gguf'
            adapter = root / 'fresh.gguf'
            model.write_bytes(b'base')
            adapter.write_bytes(b'adapter')
            meta = {
                'schema': 'atlas.bonsai.lora_seed/1',
                'adapter': str(adapter.resolve()),
                'adapter_sha256': digest(adapter),
                'base_model': str(model.resolve()),
                'base_model_sha256': digest(model),
            }
            Path(str(adapter) + '.meta.json').write_text(json.dumps(meta))
            plan = {'model': str(model), 'adapter': str(adapter)}
            self.assertEqual(MODULE._validate_adapter_seed(plan, digest(model)), digest(adapter))
            adapter.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                MODULE._validate_adapter_seed(plan, digest(model))

    def test_continued_lineage_requires_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'base.gguf'
            adapter = root / 'parent.gguf'
            windows = root / 'windows.json'
            model.write_bytes(b'base')
            adapter.write_bytes(b'adapter')
            windows.write_text('{}')
            plan = {
                'schema': 'atlas.training_run_request/1',
                'id': 'continued-step2',
                'model': str(model),
                'adapter': str(adapter),
                'windows': str(windows),
                'train_ctx': 8192,
                'lr': 1e-3,
                'kl_beta': 0.0,
                'max_grad_norm': 1.0,
                'dry_run': True,
                'output': str(root / 'out'),
                'authority': {'status': 'approved'},
                'lineage': {
                    'base_model': str(model),
                    'root_model': str(model),
                    'initialization': 'continued',
                    'parent_adapter': str(adapter),
                    'parent_run_id': 'step1',
                    'parent_adapter_sha256': digest(adapter),
                },
            }
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'requires the parent optimizer state'):
                MODULE.run(plan_path, root / 'missing-engine', root / 'out', root / 'events.ndjson')

    def test_non_fresh_lineage_is_rejected(self):
        plan = {
            'schema': 'atlas.training_run_request/1',
            'model': 'base.gguf',
            'adapter': 'fresh.gguf',
            'windows': 'windows.json',
            'train_ctx': 8192,
            'lr': 1e-3,
            'kl_beta': 0.0,
            'max_grad_norm': 1.0,
            'dry_run': True,
            'output': 'out.gguf',
            'authority': {'status': 'approved'},
            'lineage': {'base_model': 'base.gguf', 'root_model': 'base.gguf',
                        'initialization': 'resumed', 'parent_adapter': None},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'base.gguf').write_bytes(b'base')
            (root / 'fresh.gguf').write_bytes(b'adapter')
            (root / 'windows.json').write_text('{}')
            for key in ('model', 'adapter', 'windows'):
                plan[key] = str(root / Path(plan[key]).name)
            with self.assertRaises(ValueError):
                MODULE._validate_plan(plan)


if __name__ == '__main__':
    unittest.main()
