"""Stdlib-only checks for the HF specimen address space (no model runs)."""
import base64
import json
import struct
import tempfile
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from external.producers.hf_kv_twins.layout import Layout

from external.producers.hf_kv_twins.snapshot_io import read_snapshot, weight_identity

FIXTURE = ROOT / "fixtures/foundry/hf_kv_twins/request.json"


class SnapshotTests(unittest.TestCase):
    def test_counted_reads_and_explicit_control(self):
        header = json.dumps({'weight': {'dtype': 'I16', 'shape': [2, 3],
                                        'data_offsets': [0, 12]}}).encode()
        header += b' ' * (-len(header) % 8)
        data = struct.pack('<6h', 9, 8, 7, 6, 5, 4)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.safetensors'
            path.write_bytes(struct.pack('<Q', len(header)) + header + data)
            ident = weight_identity(path)
            for view, size in [('index', 0), ('slice', 4), ('tensor', 12), ('full', 12)]:
                obs = read_snapshot(path, ident, dict(view=view, tensor='weight', start=2, stop=4,
                                                      explicit_control=True, return_bytes=True))
                self.assertTrue(obs['explicit_control']['same_bytes'])
                self.assertEqual(obs['payload_bytes'], size)
                self.assertEqual(obs['read_bytes'], 8 + len(header) + size)
                self.assertEqual(obs['explicit_control']['read_bytes'], path.stat().st_size)
                if view == 'slice':
                    self.assertEqual(base64.b64decode(obs['data_base64']), struct.pack('<2h', 7, 6))
            with self.assertRaises(ValueError):
                read_snapshot(path, ident, dict(view='slice', tensor='weight', start=1, stop=7))
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                read_snapshot(path, dict(ident, model_digest='wrong'), dict(view='index', explicit_control=True))


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.request = json.loads(FIXTURE.read_text())
        self.layout = Layout.from_config(self.request['parent']['tiny_config'])

    def test_head_blocks_not_row_repetitions(self):
        self.assertEqual(self.layout.physical_map(False)['row_interval_by_logical_query'],
                         [[0, 4], [0, 4], [4, 8], [4, 8]])
        self.assertEqual(self.layout.head_map(True), [0, 1, 2, 3])
        edit = dict(self.request['case']['edit'], query_head=3)
        self.assertEqual([self.layout.edit_rows(s, edit) for s in ('shared_edit', 'single_edit', 'sync_edit')],
                         [[5], [13], [9, 13]])

    def test_reject_nonintegral_group_and_wrong_coordinate(self):
        with self.assertRaises(ValueError):
            Layout.from_config(dict(self.request['parent']['tiny_config'], num_attention_heads=3))
        case = self.request['case']
        self.layout.check_case(case, 23)
        for bad in [dict(position=True), dict(position_ids=[0]), dict(input_ids=[23]),
                    dict(layer=2), dict(cached_prefix_length=3), dict(attention_mask=[1, 1, 0, 1]),
                    dict(edit=dict(case['edit'], delta=0))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.layout.check_case(dict(case, **bad), 23)
