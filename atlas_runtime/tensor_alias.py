"""Exact touched-byte overlap for resident strided tensors; no tensor values are copied."""
import heapq
from math import gcd


def _layout(t):
    item_size = t.element_size()
    width = item_size
    axes = []
    for step, count in sorted((s * item_size, n) for n, s in zip(t.shape, t.stride()) if n > 1 and s):
        if not axes and step <= width:
            width += step * (count - 1)
        else:
            axes.append((step, count))
    start = t.storage_offset() * item_size if t.is_meta else t.data_ptr()
    return start, width, axes, start + width + sum(step * (count - 1) for step, count in axes)


def _starts(start, axes):
    if not axes:
        yield start
        return
    step, count = axes[-1]
    rest = axes[:-1]
    span = sum(s * (n - 1) for s, n in rest)
    if step >= span:
        for i in range(count):
            yield from _starts(start + i * step, rest)
    else:
        # An irregular stride can interleave rows. Merge the shortest family of sorted streams.
        index = min(range(len(axes)), key=lambda j: axes[j][1])
        step, count = axes[index]
        rest = axes[:index] + axes[index+1:]
        yield from heapq.merge(*(_starts(start + i*step, rest) for i in range(count)))


def shares_elements(left, right):
    if left.device != right.device or not left.numel() or not right.numel():
        return False
    if left.is_meta and left.untyped_storage() is not right.untyped_storage():
        return False
    a, aw, ax, aend = _layout(left)
    b, bw, bx, bend = _layout(right)
    if max(a, b) >= min(aend, bend):
        return False
    if a == b or not (ax or bx):
        return True
    period = gcd(*(s for s, _ in (*ax, *bx)))
    # Every start difference is congruent to a-b; byte intervals overlap for differences in (−aw,bw).
    if (a - b + aw - 1) % period >= aw + bw - 1:
        return False
    left_starts, right_starts = _starts(a, ax), _starts(b, bx)
    a, b = next(left_starts), next(right_starts)
    while a is not None and b is not None:
        if a + aw <= b:
            a = next(left_starts, None)
        elif b + bw <= a:
            b = next(right_starts, None)
        else:
            return True
    return False
