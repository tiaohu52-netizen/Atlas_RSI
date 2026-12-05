"""torch 模块捕获：把 nn.Module 的算子解释成 DAG。"""

from fractions import Fraction
import torch
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from .exact_graph_core import Dual, exact_fraction

def _tensor_dual(cap, tensor):
    def wrap(value):
        if isinstance(value, list):
            return [wrap(item) for item in value]
        return Dual(value, cap.dag.constant(exact_fraction(value)), cap.dag)

    return wrap(tensor.double().tolist())

def _shape(value):
    if isinstance(value, list):
        return [len(value)] + (_shape(value[0]) if value and isinstance(value[0], list) else [])
    return []

def _rows(value):
    return value if value and isinstance(value[0], list) else [value]

def _elementwise(left, right, fn):
    if isinstance(left, list) and isinstance(right, list):
        if len(left) == len(right) and (not left or not isinstance(left[0], list)):
            return [fn(a, b) for a, b in zip(left, right, strict=True)]
        return [_elementwise(a, b, fn) for a, b in zip(left, right, strict=True)]
    if isinstance(left, list):
        return [_elementwise(item, right, fn) for item in left]
    if isinstance(right, list):
        return [_elementwise(left, item, fn) for item in right]
    return fn(left, right)

def _sum_terms(vector, weights):
    total = vector[0] * weights[0]
    for value, factor in zip(vector[1:], weights[1:], strict=True):
        total = total + value * factor
    return total

def _linear(op, weight, bias):
    rows = _rows(weight)
    if op and not isinstance(op[0], list):
        return [_sum_terms(op, row) + (bias[index] if bias is not None else op[0].dag.zero)
                for index, row in enumerate(rows)]
    batch = []
    for line in op:
        output = []
        for index, row in enumerate(rows):
            total = _sum_terms(line, row)
            if bias is not None:
                total = total + bias[index]
            output.append(total)
        batch.append(output)
    return batch

def _columns(matrix):
    return [[row[index] for row in matrix] for index in range(len(matrix[0]))]

def _mean(value):
    rows = value if value and isinstance(value[0], list) else [value]
    count = len(rows) * (len(rows[0]) if rows and isinstance(rows[0], list) else 1)
    totals = []
    for column in _columns(rows) if rows and isinstance(rows[0], list) else [rows]:
        total = column[0]
        for part in column[1:]:
            total = total + part
        totals.append(total / count)
    return totals if len(totals) > 1 else totals[0]

def _sum_all(value):
    rows = value if value and isinstance(value[0], list) else [value]
    columns = _columns(rows) if rows and isinstance(rows[0], list) else [rows]
    totals = []
    for column in columns:
        total = column[0]
        for part in column[1:]:
            total = total + part
        totals.append(total)
    return totals if len(totals) > 1 else totals[0]

def _exp_dual(value):
    return Dual(mp_exp(value.value), value.dag.exp(value.node), value.dag)

def _sqrt_dual(value):
    return Dual(mp_sqrt(value.value), value.dag.sqrt(value.node), value.dag)

def _erf_dual(value):
    return Dual(mp_erf(value.value), value.dag.erf(value.node), value.dag)

def _module_softmax(value):
    rows = _rows(value)
    scaled = []
    for line in rows:
        exps = [_exp_dual(item) for item in line]
        total = exps[0]
        for part in exps[1:]:
            total = total + part
        scaled.append([item / total for item in exps])
    return scaled if value and isinstance(value[0], list) else scaled[0]

def _module_relu(cap, value, kind="relu"):
    if isinstance(value, list):
        return [_module_relu(cap, item, kind) for item in value]
    if value.value >= 0:
        cap.record_branch(value, True, kind)
        return value
    cap.record_branch(-value, True, kind + "_negative")
    return value.constant(0)

def _module_tanh(value):
    if isinstance(value, list):
        return [_module_tanh(item) for item in value]
    doubled = value + value
    one = value.constant(1)
    return one - value.constant(2) / (_exp_dual(doubled) + one)

def _module_sigmoid(value):
    if isinstance(value, list):
        return [_module_sigmoid(item) for item in value]
    one = value.constant(1)
    return one / (one + _exp_dual(-value))

def _module_gelu(value):
    if isinstance(value, list):
        return [_module_gelu(item) for item in value]
    half = value.constant(Fraction(1, 2))
    sqrt_two = _sqrt_dual(value.constant(2))
    return value * half * (value.constant(1) + _erf_dual(value / sqrt_two))

def _attribute(cap, module, name):
    value = getattr(module, name)
    if isinstance(value, torch.Tensor):
        return _tensor_dual(cap, value)
    return value

def _constant(cap, value):
    if isinstance(value, torch.Tensor):
        return _tensor_dual(cap, value)
    if isinstance(value, list):
        return [_constant(cap, item) for item in value]
    return value

def _interpret(cap, receiver, graph, arguments):
    values = {}
    environment = {}
    for index, graph_input in enumerate(graph.inputs()):
        if index == 0:
            environment[graph_input.debugName()] = receiver
            continue
        if index - 1 >= len(arguments):
            raise ValueError("module graph requests more arguments than supplied")
        values[graph_input.debugName()] = arguments[index - 1]

    def load(value):
        if value.debugName() in values:
            return values[value.debugName()]
        if value.debugName() in environment:
            return environment[value.debugName()]
        if value.node().kind() == "prim::Constant":
            return _constant(cap, value.toIValue())
        raise ValueError(f"unbound value {value.debugName()} in module graph")

    for node in graph.nodes():
        op = node.kind()
        inputs = list(node.inputs())
        outs = list(node.outputs())
        target = outs[0].debugName() if outs else None
        if op == "prim::GetAttr":
            base = environment[inputs[0].debugName()]
            attribute = _attribute(cap, base, node.s("name"))
            if isinstance(attribute, torch.nn.Module):
                environment[target] = attribute
            else:
                values[target] = attribute
            continue
        if op == "prim::Constant":
            values[target] = _constant(cap, node.output().toIValue())
            continue
        if op == "prim::CallMethod":
            method_receiver = environment[inputs[0].debugName()]
            method_name = node.s("name")
            if hasattr(method_receiver, "_c"):
                method = method_receiver._c._get_method(method_name)
            else:
                method = getattr(method_receiver, method_name)
            produced = _interpret(cap, method_receiver, method.graph,
                                  [load(value) for value in inputs[1:]])
            values[target] = produced
            continue
        if op in ("prim::ListConstruct", "prim::TupleConstruct"):
            values[target] = [load(value) for value in inputs]
            continue
        if op == "prim::CallFunction":
            source = inputs[0].node()
            function_name = source.s("name") if source.kind() == "prim::Constant" else None
            arguments = [load(value) for value in inputs[1:]]
            if function_name == "relu":
                values[target] = _module_relu(cap, arguments[0])
            elif function_name == "tanh":
                values[target] = _module_tanh(arguments[0])
            elif function_name == "sigmoid":
                values[target] = _module_sigmoid(arguments[0])
            elif function_name == "gelu":
                values[target] = _module_gelu(arguments[0])
            elif function_name == "exp":
                values[target] = _elementwise(arguments[0], 0, lambda a, _: _exp_dual(a))
            elif function_name == "sqrt":
                values[target] = _elementwise(arguments[0], 0, lambda a, _: _sqrt_dual(a))
            elif function_name == "softmax":
                values[target] = _module_softmax(arguments[0])
            else:
                raise ValueError(f"unsupported module graph function {function_name}")
            continue
        if op in ("prim::unchecked_cast", "aten::contiguous", "aten::detach", "aten::t"):
            values[target] = load(inputs[0])
            continue
        if op == "aten::linear":
            bias = None
            if len(inputs) > 2 and inputs[2].type().kind() != "NoneType":
                bias = load(inputs[2])
            values[target] = _linear(load(inputs[0]), load(inputs[1]), bias)
            continue
        if op in ("aten::add", "aten::sub", "aten::mul", "aten::div"):
            left, right = load(inputs[0]), load(inputs[1])
            alpha = 1
            if len(inputs) > 2 and inputs[2].type().kind() != "NoneType":
                alpha = load(inputs[2])
            if op == "aten::add":
                values[target] = _elementwise(left, _elementwise(right, alpha, lambda a, b: a * b), lambda a, b: a + b)
            elif op == "aten::sub":
                values[target] = _elementwise(left, _elementwise(right, alpha, lambda a, b: a * b), lambda a, b: a - b)
            elif op == "aten::mul":
                values[target] = _elementwise(left, right, lambda a, b: a * b)
            else:
                values[target] = _elementwise(left, right, lambda a, b: a / b)
            continue
        if op == "aten::neg":
            values[target] = _elementwise(load(inputs[0]), -1, lambda a, b: a * b)
            continue
        if op == "aten::relu":
            values[target] = _module_relu(cap, load(inputs[0]))
            continue
        if op == "aten::tanh":
            values[target] = _module_tanh(load(inputs[0]))
            continue
        if op == "aten::sigmoid":
            values[target] = _module_sigmoid(load(inputs[0]))
            continue
        if op == "aten::gelu":
            values[target] = _module_gelu(load(inputs[0]))
            continue
        if op == "aten::exp":
            values[target] = _elementwise(load(inputs[0]), 0, lambda a, _: _exp_dual(a))
            continue
        if op == "aten::sqrt":
            values[target] = _elementwise(load(inputs[0]), 0, lambda a, _: _sqrt_dual(a))
            continue
        if op == "aten::mean":
            values[target] = _mean(load(inputs[0]))
            continue
        if op == "aten::sum":
            values[target] = _sum_all(load(inputs[0]))
            continue
        if op == "aten::softmax":
            values[target] = _module_softmax(load(inputs[0]))
            continue
        if op == "aten::pow":
            base = load(inputs[0])
            exponent = load(inputs[1])
            if not isinstance(exponent, int) or exponent < 0:
                raise ValueError("aten::pow supports nonnegative integer exponents only")

            def power(value):
                if isinstance(value, list):
                    return [power(item) for item in value]
                total = value.dag.constant(1)
                for _ in range(exponent):
                    total = total * value
                return total

            values[target] = power(base)
            continue
        if op in ("aten::size", "aten::numel"):
            shape = _shape(load(inputs[0]))
            if op == "aten::numel":
                product = 1
                for extent in shape:
                    product *= extent
                values[target] = product
            else:
                values[target] = shape
            continue
        if op in ("aten::Int", "aten::Float", "prim::NumToTensor"):
            values[target] = load(inputs[0])
            continue
        if op == "aten::select":
            tensor = load(inputs[0])
            dimension, index = load(inputs[1]), load(inputs[2])
            values[target] = tensor[index] if dimension == 0 else _columns(tensor)[index]
            continue
        if op == "aten::cat":
            tensors = load(inputs[0])
            dimension = load(inputs[1])
            if dimension != 0:
                raise ValueError("aten::cat supports dimension 0 only")
            values[target] = [
                row
                for tensor in tensors
                for row in (tensor if tensor and isinstance(tensor[0], list) else [tensor])
            ]
            continue
        raise ValueError(f"unsupported module graph op {op}")
    produced = [load(output) for output in graph.outputs()]
    return produced[0] if len(produced) == 1 else produced

def capture_module(cap, module, symbols, shadows, extra_inputs=()):
    cap.branch_log = []
    cap.symbol_names = [str(name) for name in symbols]
    symbolic = [[]]
    for name, shadow in zip(symbols, shadows, strict=True):
        symbolic[0].append(cap.symbolic(str(name), shadow))
    arguments = [symbolic] + [_constant(cap, item) for item in extra_inputs]
    cap.outputs = _interpret(cap, module, module.graph, arguments)
    cap.branch_conditions = list(cap.branch_log)
    cap.branch_log = None
    return cap.outputs
