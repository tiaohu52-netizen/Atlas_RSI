"""Explicit causal-forward framing. A prefix cache is new for every request.

The warmup runs BEFORE capture hooks; only the suffix is tapped. Count both
actual calls. Cache lengths come from the returned cache, not token arithmetic.
"""
from __future__ import annotations
from .nodes.cache_length import CacheLengthObservation
from .nodes.generation import _split_output


def _cache_storage(cache):
    """Account for live K/V storage objects, not theoretical KV size or peak allocator usage."""
    import torch
    layers = getattr(cache, 'layers', None)
    if layers is not None:
        pairs = [(getattr(l, 'keys', None), getattr(l, 'values', None)) for l in layers]
    elif isinstance(cache, (tuple, list)):
        pairs = ([(layer[0], layer[1]) for layer in cache]
                 if all(isinstance(layer, (tuple, list)) and len(layer) >= 2 for layer in cache) else [])
    else:
        pairs = list(zip(getattr(cache, 'key_cache', []), getattr(cache, 'value_cache', [])))
    if not pairs or any(not torch.is_tensor(t) for pair in pairs for t in pair):
        return {'status': 'missing', 'reason': 'returned cache does not expose every layer K/V tensor'}
    storage_sizes, tensors = {}, []
    for i, pair in enumerate(pairs):
        for name, t in zip(('key', 'value'), pair):
            store = t.untyped_storage()
            storage_sizes[(str(t.device), store.data_ptr())] = store.nbytes()
            tensors.append({'layer': i, 'kind': name, 'shape': list(t.shape), 'dtype': str(t.dtype),
                            'tensor_bytes': t.nbytes, 'storage_bytes': store.nbytes()})
    return {'status': 'observed', 'tensors': tensors, 'unique_kv_storage_bytes': sum(storage_sizes.values()),
            'scope': 'live K/V tensor backing storage, excludes activations, allocator overhead and peaks'}


def framed_extract(model, req, ids, declaration, out, device, store):
    import torch
    from . import capture_taps

    ctx = req['forward_context']
    if not isinstance(ctx, dict) or set(ctx) - {'position_ids', 'cached_prefix_length'}:
        raise ValueError('forward_context expects position_ids and optional cached_prefix_length')
    pos = ctx.get('position_ids')
    if (not isinstance(pos, list) or len(pos) != len(ids) or
            any(type(x) is not int or x < 0 for x in pos)):
        raise ValueError('forward_context.position_ids must identify every input token')
    prefix = ctx.get('cached_prefix_length', 0)
    if type(prefix) is not int or not 0 <= prefix < len(ids):
        raise ValueError('cached_prefix_length must leave a nonempty suffix')
    if model.training:
        raise ValueError('framed extraction requires evaluation mode')
    positions = torch.tensor([pos], dtype=torch.long, device=device)
    mask = torch.ones((1, len(ids)), dtype=torch.long, device=device)
    facts = {'position_ids': pos, 'attention_mask': [1] * len(ids), 'causal': 'model causal mask',
             'use_cache': bool(prefix), 'cached_prefix_length': prefix,
             'captured_input_ids': ids[prefix:], 'captured_position_ids': pos[prefix:],
             'training': False, 'cache_reset': 'fresh per extraction', 'n_forward': 0}
    kwargs = {'use_cache': bool(prefix), 'position_ids': positions[:, prefix:], 'attention_mask': mask}
    if prefix:
        clock = CacheLengthObservation()
        with torch.no_grad():
            pre = model(input_ids=torch.tensor([ids[:prefix]], dtype=torch.long, device=device),
                        attention_mask=mask[:, :prefix], position_ids=positions[:, :prefix], use_cache=True)
        facts['n_forward'] += 1
        _, cache, _ = _split_output(pre)
        facts['cache_length_after_prefill'] = clock.observe(cache, prefix)
        facts['prefill_cache_storage'] = _cache_storage(cache)
        if cache is None or facts['cache_length_after_prefill'] not in (None, prefix):
            raise ValueError('cache does not contain the declared prefill')
        kwargs['past_key_values'] = cache
        del pre

    def call(tensor):
        result = model(input_ids=tensor, **kwargs)
        facts['n_forward'] += 1
        if prefix:
            _, suffix_cache, _ = _split_output(result)
            facts['cache_length_after_suffix'] = clock.observe(suffix_cache, tensor.shape[1])
            if facts['cache_length_after_prefill'] is None:
                facts['cache_length_after_prefill'] = clock.previous
            if clock.length is None or facts['cache_length_after_prefill'] is None:
                raise ValueError('needs_backend: returned cache must expose a token count or measurable prefix growth')
            facts['cache_length_source'] = clock.source
            if clock.axes:
                facts['cache_growth_witnesses'] = clock.growth_witnesses()
            facts['suffix_cache_storage'] = _cache_storage(suffix_cache)
            if facts['cache_length_after_suffix'] != len(ids):
                raise ValueError('cache did not extend through the declared suffix')
        return result

    results, events = capture_taps.run_capture(model, declaration, ids[prefix:], out=out, device=device,
                                              store=store, forward_call=call)
    return results, events, facts
