"""Targeted, offline public CLI test. Only tiny weights in a temporary directory."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get('ATLAS_BIN', ROOT / 'target/debug' / ('atlas.exe' if os.name == 'nt' else 'atlas')))
HF = all(importlib.util.find_spec(n) for n in ('torch', 'transformers', 'safetensors', 'numpy'))


@unittest.skipUnless(HF and ATLAS.is_file(), 'requires installed HF stack and existing atlas binary')
class PublicCapture(unittest.TestCase):
    def atlas(self, args, success=True):
        env = dict(os.environ, ATLAS_PYTHON=sys.executable, ATLAS_WORKER=str(ROOT / 'python/atlas_worker.py'),
                   ATLAS_BIN=str(ATLAS), HF_HUB_OFFLINE='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
                   HF_HUB_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='1')
        p = subprocess.run([str(ATLAS), *args], cwd=ROOT, capture_output=True, encoding='utf-8',
                           errors='replace', env=env, timeout=90)
        if success:
            self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        else:
            self.assertNotEqual(p.returncode, 0)
        return p.stdout

    def worker(self, req):
        text = self.atlas(['worker', '--request', json.dumps(req), '--device', 'cpu'])
        return [json.loads(line) for line in text.splitlines()]

    def test_local_parent_stays_read_only_and_requires_write_authority(self):
        # An offline HF checkpoint, NOT external SmolLM2 verification.
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        sys.path.insert(0, str(ROOT))
        from external.producers.hf_kv_twins.experiment import prepare
        with tempfile.TemporaryDirectory() as tmp:
            original, out = Path(tmp)/'local', Path(tmp)/'derived'
            req = json.loads((ROOT / 'fixtures/foundry/hf_kv_twins/request.json').read_bytes())
            cfg = LlamaConfig.from_dict(req['parent']['tiny_config'])
            with torch.random.fork_rng(devices=[]):
                LlamaForCausalLM(cfg).save_pretrained(original)
            weight = original/'model.safetensors'
            digest = 'sha256:' + hashlib.sha256(weight.read_bytes()).hexdigest()
            req.update(parent={'local_dir': str(original)}, out=str(out))
            with self.assertRaises(PermissionError):
                prepare(dict(req, authority='read'), 'cpu')
            with self.assertRaisesRegex(ValueError, 'inside the source'):
                prepare(dict(req, out=str(original/'derived')), 'cpu')
            self.assertFalse(out.exists())
            # Single public request: explicitly create all states, then measure.
            req['case'].pop('cached_prefix_length')
            stream = self.worker(dict(req, mode='run'))
            self.assertEqual(stream[-1]['done']['n_forward'], 5)
            self.assertEqual(stream[0]['observe']['value']['anchor']['predictions'], [])
            m = json.loads((out/'prepared.json').read_bytes())
            self.assertEqual(m['model_digest'], digest)
            self.assertEqual(m['origin']['source_weight_digest'], digest)
            for arm, expected_synthetic in [('parent', False), ('expanded', True)]:
                session = json.loads((out/'observed'/arm/'full/session.json').read_bytes())
                self.assertIs(session['meta']['synthetic'], expected_synthetic)
            with self.assertRaises(FileExistsError):
                prepare(req, 'cpu')
            self.assertEqual('sha256:' + hashlib.sha256(weight.read_bytes()).hexdigest(), digest)

    def test_offline_snapshots_edits_cache_and_measurement_replay(self):
        from safetensors.torch import load_file
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'pair'
            req = json.loads((ROOT / 'fixtures/foundry/hf_kv_twins/request.json').read_bytes())
            req['out'] = str(root)
            exp = Path(tmp) / 'experiment.json'
            exp.write_text(json.dumps(req))
            route = {'op': 'foundry_specimen', 'experiment_file': str(exp)}
            first = self.worker(route)
            self.assertEqual(first[-1]['done']['n_forward'], 0)
            self.assertFalse((root / 'observed').exists())
            m = json.loads((root / 'prepared.json').read_bytes())
            template = json.loads((root / 'prediction_template.json').read_bytes())
            self.assertTrue(all(p['value'] is None for p in template['predictions']))
            self.assertFalse(template['observations'])
            states = {k: load_file(str(root / 'states' / k / 'model.safetensors')) for k in m['states']}
            for arm, st in m['states'].items():
                raw = (root / 'states' / arm / 'model.safetensors').read_bytes()
                self.assertEqual(st['model_digest'], 'sha256:' + hashlib.sha256(raw).hexdigest())
            for name, left in states['parent'].items():
                right = states['expanded'][name]
                if '.k_proj.' in name or '.v_proj.' in name:
                    for head, group in enumerate([0, 0, 1, 1]):
                        self.assertTrue(torch.equal(left[group*4:group*4+4], right[head*4:head*4+4]))
                else:
                    self.assertTrue(torch.equal(left, right), name)
            weight = 'model.layers.1.self_attn.v_proj.weight'
            for arm, base, rows in [('shared_edit', 'parent', [5]), ('single_edit', 'expanded', [9]),
                                    ('sync_edit', 'expanded', [9, 13])]:
                for name, child in states[arm].items():
                    changed = (child != states[base][name]).nonzero().tolist()
                    self.assertEqual(changed, [[i, 3] for i in rows] if name == weight else [], (arm, name))
            r = dict(op='foundry_specimen', prepared_dir=str(root))
            predicted_path = root / 'predictions.json'
            prediction = self.worker(dict(r, mode='predict', prediction_out=str(predicted_path), tolerance=1e-5))
            self.assertEqual(prediction[-1]['done']['n_forward'], 1)
            frozen = predicted_path.read_bytes()
            pre = json.loads(frozen)
            self.assertFalse(pre['observations'])
            self.assertFalse((root / 'observed').exists())
            self.assertEqual(len(pre['predictions']), 16)  # four delta arms x four heads; no logit oracle
            obs = self.worker(dict(r, mode='observe'))
            self.assertEqual(obs[-1]['done']['n_forward'], 15)  # five full + five (prefill, suffix)
            report = json.loads((root / 'observed/report.json').read_bytes())
            anchor = report['anchor']
            self.assertEqual(obs[0]['observe']['value']['anchor'], anchor)
            self.assertEqual(anchor['predictions'], [])
            self.assertEqual(frozen, predicted_path.read_bytes())
            actual = {a['case_id']: a for a in anchor['observations']}
            for row in pre['predictions']:
                obs_row = actual[row['case_id']]
                for key in ('model_digest', 'conditions_digest', 'target'):
                    self.assertEqual(row[key], obs_row[key])
                self.assertLessEqual(abs(obs_row['value'] - row['value']), row['tolerance'])
            self.assertEqual(set(p['case_id'] for p in template['predictions']),
                             set(o['case_id'] for o in anchor['observations']))
            for arm, frames in report['sessions'].items():
                full, cached = frames['full'], frames['cached']
                self.assertEqual(full['model_digest'], m['states'][arm]['model_digest'])
                self.assertEqual(cached['forward_context']['cache_length_after_prefill'], 2)
                self.assertEqual(cached['forward_context']['cache_length_after_suffix'], 4)
                # Only the two FP32 K/V storages per layer; not a peak-memory claim.
                count = 2 if arm in ('parent', 'shared_edit') else 4
                for phase, n in [('prefill', 2), ('suffix', 4)]:
                    storage = cached['forward_context'][phase + '_cache_storage']
                    self.assertEqual([t['shape'] for t in storage['tensors']], [[1, count, n, 4]] * 4)
                    self.assertGreater(storage['unique_kv_storage_bytes'], 0)  # backing capacity is backend-dependent
                self.assertLessEqual(max(cached['max_abs_vs_uncached'].values()), 1e-5)
            diffs = report['max_abs_contrasts']
            for pair in ['expanded-parent', 'sync_edit-shared_edit']:
                self.assertLessEqual(max(diffs[pair].values()), 1e-5)
            for arm, changed in [('shared_edit', [2, 3]), ('single_edit', [2]), ('sync_edit', [2, 3])]:
                rows = [o for o in anchor['observations'] if o['case_id'].startswith(arm+'/head.')]
                self.assertEqual([int(o['target'].split('.')[1]) for o in rows if abs(o['value']) > 1e-5], changed)
            def get_read(mode, **kw):
                return self.worker(dict(r, mode='read', state='single_edit', query=dict(view=mode, **kw)))[0]['observe']['value']
            sl = get_read('slice', tensor=weight, start=9*16+3, stop=9*16+4, explicit_control=True, return_bytes=True)
            self.assertEqual(struct.unpack('<f', base64.b64decode(sl['data_base64']))[0], states['single_edit'][weight][9,3].item())
            self.assertTrue(sl['explicit_control']['same_bytes'])
            self.assertLess(sl['read_bytes'], sl['explicit_control']['read_bytes'])
            # Reuse the exact cached-capture request with a fresh output directory,
            # via the public measurement command, including Rust session validation/export.
            cached = report['sessions']['single_edit']['cached']
            replay = Path(tmp)/'replay'
            self.atlas(['measurement', 'capture', '--request', cached['capture_request'], '--dir', str(replay),
                        '--device', 'cpu', '--out', str(Path(tmp)/'session.json')])
            session = json.loads((replay/'session.json').read_bytes())
            self.assertEqual(cached['payloads'], {a['id']: a['digest'] for a in session['artifacts']})
            self.atlas(['measurement','export','--session', str(replay/'session.json'),'--artifact','logits',
                        '--out',str(Path(tmp)/'logits.json')])
            exported = json.loads((Path(tmp)/'logits.json').read_bytes())
            self.assertEqual(exported['shape'], [1, 1, 23])
            vector = exported['tensor'][0][0]
            self.assertEqual(vector[7], struct.unpack('<23f', Path(session['artifacts'][1]['payload_path']).read_bytes())[7])
            # A versioned file must not be silently reloaded after tampering.
            ckpt = root / 'states/single_edit/model.safetensors'
            with ckpt.open('r+b') as f:
                f.seek(-1, 2)
                x = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([x ^ 1]))
            bad = self.atlas(['measurement', 'capture', '--request', cached['capture_request'],
                              '--dir', str(Path(tmp)/'bad'), '--device', 'cpu'], success=False)
            self.assertIn('model_digest mismatch', bad)
            self.assertFalse((Path(tmp)/'bad/session.json').exists())
