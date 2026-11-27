"""Derive candidate input types and shapes from how a serialized graph uses each input."""
import torch


def graph_inputs(model, names):
    graph = getattr(model, "inlined_graph", None)
    if graph is None:
        return None
    values = list(graph.inputs())
    schema = model.forward.schema
    ports = {v: a.name for a, v in zip(schema.arguments, values) if a.name in names}
    attrs = {values[0]: model} if values and values[0].type().kind() == "ClassType" else {}
    guesses = {}
    def propose(v, shape, dtype):
        if v in ports and all(isinstance(n, int) and n > 0 for n in shape):
            guesses.setdefault(ports[v], (tuple(shape), dtype))
    for node in graph.nodes():
        kind = node.kind()
        args, outs = list(node.inputs()), list(node.outputs())
        if len(outs) != 1:
            continue
        out = outs[0]
        operands = [attrs.get(v) for v in args]
        if kind == "prim::Constant":
            attrs[out] = out.toIValue()
        elif kind == "prim::ListConstruct":
            attrs[out] = operands
        elif kind == "prim::GetAttr" and operands[0] is not None:
            attrs[out] = getattr(operands[0], node.s("name"), None)
        elif kind == "aten::embedding" and torch.is_tensor(operands[0]):
            propose(args[1], (1, 2), torch.long)
        elif kind == "aten::linear" and torch.is_tensor(operands[1]):
            propose(args[0], (1, operands[1].shape[-1]), operands[1].dtype)
        elif kind in ("aten::conv1d", "aten::conv2d", "aten::conv3d", "aten::_convolution"):
            weight = operands[1]
            if not torch.is_tensor(weight) or weight.ndim < 3:
                continue
            stride, dilation = operands[3], operands[5]
            groups = operands[8] if kind == "aten::_convolution" else operands[6]
            if kind == "aten::_convolution" and operands[6] is not False:
                continue
            if isinstance(groups, int) and all(isinstance(xs, list) and len(xs)==weight.ndim-2
                    and all(isinstance(i, int) for i in xs) for xs in (stride, dilation)):
                size = [1+(k-1)*d+s for k,d,s in zip(weight.shape[2:], dilation, stride)]
                propose(args[0], (1, weight.shape[1]*groups, *size), weight.dtype)
        elif kind in ("aten::to", "aten::contiguous", "aten::clone", "aten::detach", "aten::relu"):
            if args[0] in ports:
                ports[out] = ports[args[0]]
            if torch.is_tensor(operands[0]):
                attrs[out] = operands[0]  # Only its broadcast shape is used downstream.
        elif kind in ("aten::mul", "aten::add", "aten::sub"):
            for i in (0, 1):
                other = operands[1-i]
                if torch.is_tensor(other) and other.ndim:
                    propose(args[i], other.shape, other.dtype if other.is_floating_point() else torch.float32)
            if all(torch.is_tensor(op) for op in operands[:2]):
                # Retain shape only, without executing weight arithmetic.
                attrs[out] = torch.empty(torch.broadcast_shapes(operands[0].shape, operands[1].shape), device="meta")
    return [guesses[k] for k in names] if names and all(k in guesses for k in names) else None
