"""A parent-only preregistration test; no edited snapshot or oracle capture is built."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from external.producers.hf_kv_twins import preregister
from external.producers.hf_kv_twins.experiment import addresses, envelope, make_conditions, runtime
from external.producers.hf_kv_twins.layout import BASE, Layout, digest


class RoutingTests(unittest.TestCase):
    def test_distinct_attention_in_three_queries_bound_to_one_v_head(self):
        layout = Layout(heads=6, groups=2, dim=2, width=8, layers=2)
        edit = dict(query_head=4, v_component=1, input_column=7)
        # All six heads see the same x, not the same attention distribution.
        x = [4., -2., 3.]
        alpha = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                 [.5, .5, 0.], [0., .25, .75], [.25, .5, .25]]
        values = preregister._head_deltas(layout, edit, x, alpha, -2.)
        self.assertEqual(values['shared_edit'], [0., 0., 0., -2., -3.5, -1.5])
        self.assertEqual(values['sync_edit'], values['shared_edit'])
        self.assertEqual(values['single_edit'], [0., 0., 0., 0., -3.5, 0.])
        self.assertEqual(values['expanded'], [0.] * 6)

    def test_absolute_tolerance_is_required_before_reading_any_model(self):
        for bad in (None, True, -1, float('nan'), float('inf')):
            with self.subTest(tolerance=bad), self.assertRaisesRegex(ValueError, 'tolerance'):
                preregister.predict(Path('not-a-prepared-run'), {}, device='cpu', tolerance=bad)


def _sha(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


class ParentOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from safetensors.torch import save_file
            from transformers import LlamaConfig, LlamaForCausalLM
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f'optional local HF fixture needs {exc.name}') from exc
        cls.torch, cls.model_type = torch, LlamaForCausalLM
        cls.cfg_type, cls.save_file = LlamaConfig, staticmethod(save_file)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        parent = self.root / 'states' / 'parent'
        parent.mkdir(parents=True)
        torch = self.torch
        cfg = self.cfg_type(vocab_size=9, hidden_size=12, intermediate_size=8, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=2,
                            attention_dropout=0.8, tie_word_embeddings=True, rms_norm_eps=1e-5)
        cfg._attn_implementation = 'eager'
        self.case = dict(input_ids=[1, 2, 3, 4], position_ids=[1, 3, 6, 8], position=2, layer=1,
                         logit_token=7, cached_prefix_length=2,
                         edit=dict(query_head=3, v_component=1, input_column=5, delta=0.01))
        # The first layer's residual is identity; layer 1's norm doubles column 5.
        # At head_dim=2, native RoPE contributes cos(pos_q - pos_k) to our dot product.
        self.pairs = [(1, 2), (2, -1), (-1, 3), (4, -4)]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = self.model_type(cfg).bfloat16()
            for p in model.parameters():
                p.zero_()
            for i, (a, b) in enumerate(self.pairs, 1):
                model.model.embed_tokens.weight[i, 0] = a
                model.model.embed_tokens.weight[i, 5] = b
            lay = model.model.layers[1]
            lay.input_layernorm.weight.fill_(1.)
            lay.input_layernorm.weight[5] = 2.
            for h in range(4):
                lay.self_attn.q_proj.weight[2 * h, 0] = (h + 1) / 4
            for g in range(2):
                lay.self_attn.k_proj.weight[2 * g, 5] = (g + 1) / 4
                lay.self_attn.v_proj.weight[2 * g + 1, 5] = (2., 1.)[g]
            tensors = model.state_dict()
            tensors.pop('lm_head.weight')  # HF can serialize a tied embedding just once.
            self.save_file(tensors, str(parent / 'model.safetensors'), metadata={'format': 'pt'})
        cfg.save_pretrained(str(parent))
        self.config_json = json.loads((parent / 'config.json').read_bytes())
        self.layout = Layout.from_config(self.config_json)
        # Only parent files exist. Child *metadata* identifies the prepared conditions,
        # but supplies neither an edited model nor a usable before/after reading.
        self.states = {arm: {'model_digest': _sha(arm.encode()), 'config_digest': _sha(arm.encode()),
                             'edits': ['not a source of the stored step']} for arm in BASE}
        self.states['parent'] = {key: _sha((parent / name).read_bytes()) for key, name in (
            ('model_digest', 'model.safetensors'), ('config_digest', 'config.json'))}
        self.template_path = self.root / 'prediction_template.json'
        self.make_public_template()

    def make_public_template(self):
        conditions = make_conditions(self.case, self.layout, self.states, runtime('cpu'))
        self.manifest = dict(producer='hf_kv_twins/1', model_digest=self.states['parent']['model_digest'],
                             source='seeded_hf_llama', condition='parent-only unit fixture',
                             states=self.states, case=self.case, conditions=conditions,
                             conditions_digest=digest(conditions))
        self.template = envelope(self.manifest)
        self.template.update(conditions=conditions, conditions_digest=self.manifest['conditions_digest'],
                             predictions=[dict(row, theory=None, value=None, tolerance=None)
                                          for _, _, row in addresses(self.manifest)])
        self.template_path.write_text(json.dumps(self.template), encoding='utf-8')

    def predict(self):
        return preregister.predict(self.root, self.manifest, device='cpu', tolerance=0.000123)

    def test_one_frozen_forward_matches_independent_rms_rope_and_binding_calculation(self):
        calls = []

        def count(module, _args):
            if isinstance(module, self.model_type):
                calls.append((module.training, self.torch.is_grad_enabled(),
                              any(p.requires_grad for p in module.parameters())))

        with self.torch.nn.modules.module.register_module_forward_pre_hook(count):
            result = self.predict()
        self.assertEqual(calls, [(False, False, False)])
        json.dumps(result, allow_nan=False)
        for key in ('schema', 'source', 'condition', 'model_digest', 'conditions_digest'):
            self.assertEqual(result[key], self.template[key])
        self.assertEqual(result['observations'], [])
        self.assertEqual(json.loads(self.template_path.read_bytes()), self.template)
        b = result['baseline']
        self.assertEqual(b['model_digest'], self.states['parent']['model_digest'])
        self.assertEqual(b['config_digest'], self.states['parent']['config_digest'])
        self.assertEqual(b['cost']['n_forward'], 1)
        self.assertEqual(b['cost']['child_forwards'], 0)
        self.assertEqual(b['attention_mask'], [1] * 4)
        self.assertEqual(b['position_ids'], self.case['position_ids'])
        self.assertEqual(b['stored_edit']['dtype'], 'torch.bfloat16')
        # 1 + .01 rounded *in BF16*, before the checkpoint is loaded for FP32 inference.
        step = 1. / 128
        self.assertEqual(b['stored_edit']['delta_stored'], step)
        self.assertNotEqual(step, self.case['edit']['delta'])
        rows = {p['case_id']: p for p in result['predictions']}
        coordinates = {p['case_id']: p for p in self.template['predictions']}
        self.assertEqual(len(result['predictions']), 4 * 4)
        self.assertEqual(len(rows), 4 * 4)  # no logits and no baseline measurements scored as predictions
        normalized = [(a / math.sqrt((a*a + c*c) / 12 + 1e-5),
                       2*c / math.sqrt((a*a + c*c) / 12 + 1e-5)) for a, c in self.pairs]
        for i, expected in enumerate(normalized):
            self.assertAlmostEqual(b['v_proj_input'][i][0], expected[0], places=5)
            self.assertAlmostEqual(b['v_proj_input'][i][5], expected[1], places=5)
        p = self.case['position']
        pos = self.case['position_ids']
        for h in range(4):
            g = h // 2
            scores = [normalized[p][0] * (h+1)/4 * c * (g+1)/4 *
                      math.cos(pos[p] - pos[i]) / math.sqrt(2) for i, (_, c) in enumerate(normalized[:p+1])]
            exp = [math.exp(s - max(scores)) for s in scores]
            probabilities = [e/sum(exp) for e in exp] + [0.]  # future token has exactly zero mass
            for actual, expected in zip(b['attention_probabilities'][h], probabilities, strict=True):
                self.assertAlmostEqual(actual, expected, places=6)
            weighted = sum(w * c for w, (_, c) in zip(probabilities, normalized, strict=True))
            self.assertAlmostEqual(b['o_proj_input_component'][h], (2., 1.)[g] * weighted, places=5)
            for arm, hit in [('shared_edit', h in (2, 3)), ('sync_edit', h in (2, 3)),
                             ('single_edit', h == 3), ('expanded', False)]:
                cid = f'{arm}/head.{h}.delta'
                row = rows[cid]
                for key in ('case_id', 'target', 'conditions_digest', 'model_digest'):
                    self.assertEqual(row[key], coordinates[cid][key])
                self.assertTrue(row['theory'])
                self.assertEqual(row['tolerance'], 0.000123)
                if hit:
                    self.assertAlmostEqual(row['value'], step * weighted, places=7)
                else:
                    self.assertEqual(row['value'], 0.)

    def test_no_attentions_is_not_a_uniform_or_zero_forecast(self):
        original = self.model_type.forward

        def no_attentions(instance, *args, **kwargs):
            result = original(instance, *args, **kwargs)
            result.attentions = None
            return result

        with mock.patch.object(self.model_type, 'forward', no_attentions):
            with self.assertRaisesRegex(ValueError, 'needs_backend:.*attention'):
                self.predict()

    def test_wrong_checkpoint_and_prefilled_or_wrong_coordinates_are_rejected(self):
        def rejected(template, message):
            self.template_path.write_text(json.dumps(template), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, message):
                self.predict()

        rejected(dict(self.template, observations=[{}]), 'observation')
        row = next(r for r in self.template['predictions'] if r['case_id'] == 'single_edit/head.3.delta')
        row['value'] = 42
        rejected(self.template, 'blank|prefilled')
        row['value'] = None
        row['conditions_digest'] = _sha(b'different position')
        rejected(self.template, 'coordinate|identity')
        self.make_public_template()
        weights = self.root / 'states' / 'parent' / 'model.safetensors'
        weights.write_bytes(b'not the parent prepared for this case')
        with self.assertRaisesRegex(ValueError, 'digest|SHA-256'):
            self.predict()
