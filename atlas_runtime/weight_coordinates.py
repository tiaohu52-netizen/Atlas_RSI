"""Reversible directions on selected stored coefficients of one resident model."""
import hashlib
import math

import torch

from .parameter_edit import ParameterEditRestoreError
from . import weight_journal


class WeightCoordinates:
    """Journal original bits once. Tile size affects transfer size, never the random direction."""

    def __init__(self, model, axes, tile_elements, journal="disk"):
        if type(tile_elements) is not int or tile_elements < 1 or not axes or journal not in ("disk","cpu"):
            raise ValueError("supply weight axes, a positive tile size and a disk or CPU journal")
        self.tile = tile_elements
        self.journal = journal
        self.blocks = []
        self.before = []
        self.keys = {}
        self.by_device = {}
        self.bytes = self.peak_elements = self.read_bytes = 0
        self.written = self.kept = False
        spans = []
        params = dict(model.named_parameters(remove_duplicate=False))
        for axis in axes:
            p = params[axis["parameter"]].detach()
            start, stop = axis.get("start",0), axis.get("stop",p.numel())
            if (not p.is_contiguous() or not p.is_floating_point() or p.is_meta or
                    type(start) is not int or type(stop) is not int or not 0<=start<stop<=p.numel()):
                raise ValueError("this coordinate requires a contiguous real stored parameter and a valid flat range")
            view = p.view(-1)[start:stop]
            lo, hi = view.data_ptr(), view.data_ptr()+view.nbytes
            if any(d==p.device and lo<b and a<hi for d,a,b in spans):
                raise ValueError("weight coordinate ranges overlap in physical storage")
            spans.append((p.device,lo,hi))
            slope, seed = float(axis.get("scale",1)), axis.get("seed")
            if not math.isfinite(slope) or seed is not None and (type(seed) is not int or not 0<=seed<2**64):
                raise ValueError("need a finite coordinate scale and an optional unsigned 64-bit seed")
            direction = axis.get("direction")
            if direction is not None:
                direction = torch.as_tensor(direction, dtype=torch.float64, device="cpu")
                if seed is not None or direction.shape != (stop-start,) or not torch.isfinite(direction).all():
                    raise ValueError("an explicit coordinate needs one finite coefficient per stored element and no seed")
            self.blocks.append((axis["parameter"], start, stop, view, slope, seed, self.bytes, direction))
            self.bytes += view.nbytes
            self.by_device[str(p.device)] = self.by_device.get(str(p.device),0) + view.nbytes

    def __enter__(self):
        import io
        if self.journal == "cpu":
            self.file = io.BytesIO()
        else:
            self.file = weight_journal.open_disk()
        try:
            for _,_,_,view,_,_,_,_ in self.blocks:
                self.before.append(weight_journal.store_bits(self.file, view, self.tile))
            return self
        except BaseException:
            self.file.close()
            raise

    def tiles(self, block, level):
        import numpy as np
        _, start, _, view, scale, seed, offset, direction = block
        for index, (part, original) in enumerate(weight_journal.originals(self.file, offset, view, self.tile)):
            i = index * self.tile
            self.read_bytes += part.nbytes
            self.peak_elements = max(self.peak_elements,part.numel())
            if level and scale:
                delta = level * scale
                if direction is not None:
                    delta = direction[i:i+part.numel()] * delta
                elif seed is not None:
                    # SplitMix64 keyed by the logical coefficient index.
                    z = np.arange(start+i,start+i+part.numel(),dtype=np.uint64) + np.uint64(seed)
                    z = (z ^ (z >> 30))*np.uint64(0xbf58476d1ce4e5b9)
                    z = (z ^ (z >> 27))*np.uint64(0x94d049bb133111eb)
                    signs = torch.from_numpy(((z ^ (z >> 31)) >> 63).astype("int8")*2-1)
                    delta = signs.to(torch.float64)*delta
                original = (original.double()+delta).to(view.dtype)
                if not torch.isfinite(original).all():
                    raise ValueError("coordinate overflows the stored weight dtype")
            yield part, original

    def physical_key(self, point):
        if len(point) != len(self.blocks) or not all(math.isfinite(v) for v in point):
            raise ValueError("invalid weight-coordinate point")
        keys = []
        for i,(block,level) in enumerate(zip(self.blocks,point)):
            k = i, level
            if k not in self.keys:
                h = hashlib.sha256()
                for _, value in self.tiles(block,level):
                    h.update(value.view(torch.uint8).numpy())
                self.keys[k] = h.hexdigest()
            keys.append(self.keys[k])
        return tuple(keys)

    @torch.no_grad()
    def apply(self, coordinates):
        if len(coordinates)!=len(self.blocks) or not all(math.isfinite(x) for x in coordinates):
            raise ValueError("point differs from the finite weight-coordinate space")
        self.written = True
        for level, block in zip(coordinates, self.blocks):
            for part, original in self.tiles(block, level):
                part.copy_(original)

    def receipts(self):
        result = []
        for previous,(name,start,stop,view,_,_,_,_) in zip(self.before,self.blocks):
            h = hashlib.sha256()
            for part in weight_journal.tiles(view,self.tile):
                h.update(part.view(torch.uint8).cpu().numpy())
            current = "sha256:"+h.hexdigest()
            result.append(dict(parameter=name, flat_range=[start,stop], dtype=str(view.dtype),
                               before_digest=previous, after_digest=current, changed=previous!=current))
        return result

    def __exit__(self, kind, error, traceback):
        try:
            if self.written and (not self.kept or kind is not None):
                try:
                    self.apply([0.]*len(self.blocks))
                    if any(r["changed"] for r in self.receipts()):
                        raise RuntimeError("stored bits differ after rollback")
                except BaseException as failure:
                    raise ParameterEditRestoreError("weight-coordinate rollback could not be verified") from failure
        finally:
            self.file.close()
