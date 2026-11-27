"""Transactional changes of basis inside explicitly bound affine attention projections."""
from contextlib import contextmanager

import torch


class Projection:
    def __init__(self, model, spec, columns):
        module = model.get_submodule(spec["module"])
        if "output_axis" not in spec and not isinstance(module, torch.nn.Linear):
            raise NotImplementedError("needs_backend: declare output_axis and affine weight/bias attributes for this map")
        output_axis = spec.get("output_axis", 0)
        if type(output_axis) is not int or output_axis not in (0,1):
            raise ValueError("declare output_axis 0 or 1 of the affine weight")
        weight = getattr(module, spec.get("weight_attribute","weight"))
        bias_attr = spec.get("bias_attribute","bias")
        bias = getattr(module,bias_attr) if bias_attr is not None else None
        if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
            raise ValueError("declare a registered two-dimensional affine weight")
        if bias is not None and (not isinstance(bias,torch.nn.Parameter) or
                                 bias.shape != (weight.shape[output_axis],)):
            raise ValueError("declared bias must have one registered parameter per affine output")
        self.indices = spec["indices"]
        if (not self.indices or any(type(i) is not int for i in self.indices)
                or len(set(self.indices)) != len(self.indices)):
            raise ValueError("projection coordinates must be distinct integers")
        self.columns = columns
        self.axis = 1-output_axis if columns else output_axis
        self.params = [weight]
        if not columns and bias is not None:
            self.params.append(bias)
        if min(self.indices) < 0 or max(self.indices) >= weight.shape[self.axis]:
            raise ValueError("projection coordinate out of bounds")
        for p in self.params:
            if not p.is_floating_point() or p.layout != torch.strided or p.is_meta:
                raise ValueError("a materialized floating affine parameter is required")
        self.ix = torch.tensor(self.indices, device=weight.device)
        self.original = [p.index_select(self.axis_of(p), self.ix).detach().clone() for p in self.params]

    def axis_of(self, p):
        return self.axis if p is self.params[0] else 0

    def write(self, parameter, block):
        stored = block.to(parameter)
        if not torch.isfinite(stored).all():
            raise ValueError("nonfinite coordinate intervention in physical storage")
        parameter.index_copy_(self.axis_of(parameter), self.ix, stored)

    def restore(self):
        for p, block in zip(self.params, self.original, strict=True):
            p.index_copy_(self.axis_of(p), self.ix, block)

    def change_basis(self, matrix):
        for p in self.params:
            axis = self.axis_of(p)
            selected = p.index_select(axis, self.ix).movedim(axis,0).double()
            transform = (matrix.T if self.columns else matrix).to(device=p.device)
            self.write(p, (transform @ selected).movedim(0,axis))


class Coordinates:
    def __init__(self, model, bindings):
        self.q = [Projection(model, b, False) for b in bindings["q"]]
        self.k = Projection(model, bindings["k"], False)
        self.v = Projection(model, bindings["v"], False)
        self.o = [Projection(model, b, True) for b in bindings["o"]]
        self.blocks = [*self.q, self.k, self.v, *self.o]
        if (not self.q or len(self.q) != len(self.o)
                or any(len(b.indices) != len(self.k.indices) for b in self.q)
                or any(len(b.indices) != len(self.v.indices) for b in self.o)):
            raise ValueError("pair every query with its shared key and every output with its shared value")
        slots = {}
        for block in self.blocks:
            for p in block.params:
                storage = p.device, p.untyped_storage().data_ptr()
                indices = set(block.indices)
                physical_axis = block.axis_of(p)
                if storage in slots:
                    old, axis, used = slots[storage]
                    if old is not p or axis != physical_axis or not used.isdisjoint(indices):
                        raise ValueError("overlapping or ambiguously aliased attention coordinates")
                    used.update(indices)
                else:
                    slots[storage] = p, physical_axis, indices

    def transform(self, a, c, paired=True, query_partners=None):
        indices = list(range(len(self.q))) if query_partners is None else query_partners
        if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < len(self.q) for i in indices):
            raise ValueError("invalid query-partner indices")
        for i in indices:
            self.q[i].change_basis(a)
        self.v.change_basis(c)
        if paired:
            self.k.change_basis(torch.linalg.inv(a).T)
            cinv = torch.linalg.inv(c)
            for o in self.o:
                o.change_basis(cinv)

    def edit(self, spec):
        role = spec["role"]
        if role in ("q", "o"):
            group = getattr(self, role)
            h = spec["head"]
            if type(h) is not int or not 0 <= h < len(group):
                raise ValueError("edit head is outside the selected query group")
            block = group[h]
        elif role in ("k", "v"):
            block = getattr(self, role)
        else:
            raise ValueError("supply one affine q, k, v or o weight edit")
        p = block.params[0]
        i, j = spec["coordinate"], spec["input_column"] if role != "o" else spec["output_row"]
        if (type(i) is not int or type(j) is not int or not 0 <= i < len(block.indices)
                or not 0 <= j < p.shape[1-block.axis]):
            raise ValueError("edit outside the physical affine weight")
        address = (j, block.indices[i]) if block.axis else (block.indices[i], j)
        delta = float(spec["delta"])
        old = p[address].double()
        new = (old + delta).to(p)
        if not torch.isfinite(new) or old == new.double():
            raise ValueError("edit must yield a finite, nonzero stored displacement")
        p[address] = new

    @contextmanager
    def trial(self):
        try:
            yield
        finally:
            for block in self.blocks:
                block.restore()


def matrices(spec, coordinates):
    result = []
    for name, width in (("qk", len(coordinates.k.indices)), ("ov", len(coordinates.v.indices))):
        m = torch.tensor(spec[name], dtype=torch.float64)
        if m.shape != (width, width) or not torch.isfinite(m).all():
            raise ValueError("transform must be a finite square matrix matching the bound coordinates")
        try:
            inv = torch.linalg.inv(m)
        except torch.linalg.LinAlgError as exc:
            raise ValueError("singular coordinate transform") from exc
        if not torch.isfinite(inv).all():
            raise ValueError("nonfinite inverse")
        result.append(m)
    return result

