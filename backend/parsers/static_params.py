"""Estimate parameter counts from common PyTorch layer declarations."""

import ast
from math import prod

from backend.parsers.module_collector import collect_trainable_modules


_PARAMETER_FREE = {
    "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
    "AvgPool1d", "AvgPool2d", "AvgPool3d", "CrossEntropyLoss",
    "Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "Flatten",
    "GELU", "Identity", "LeakyReLU", "MaxPool1d", "MaxPool2d",
    "MaxPool3d", "ReLU", "ReLU6", "Sigmoid", "SiLU", "Softmax", "Tanh",
}


def _literal(node, values):
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_literal(item, values) for item in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
        left = _literal(node.left, values)
        right = _literal(node.right, values)
        if type(left) is not int or type(right) is not int or max(abs(left), abs(right)) > 10**12:
            raise ValueError("Unsupported arithmetic in layer dimensions.")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left // right
    return ast.literal_eval(node)


def _layer_params(call, values):
    if not isinstance(call, ast.Call):
        raise ValueError("Expected a layer declaration.")
    name = ast.unparse(call.func)
    if not name.startswith(("nn.", "torch.nn.")):
        raise ValueError(f"Unsupported layer {name}.")
    layer = name.rsplit(".", 1)[-1]

    def get_argument(key, position, default=None):
        node = next((item.value for item in call.keywords if item.arg == key), None)
        if node is None and position < len(call.args):
            node = call.args[position]
        return default if node is None else _literal(node, values)

    if layer in _PARAMETER_FREE:
        return 0
    if any(item.arg is None for item in call.keywords) or any(isinstance(arg, ast.Starred) for arg in call.args):
        raise ValueError("Expanded layer arguments are unsupported.")
    if layer in {"Sequential", "ModuleList"}:
        children = call.args
        if layer == "ModuleList" and len(children) == 1 and isinstance(children[0], (ast.List, ast.Tuple)):
            children = children[0].elts
        return sum(_layer_params(child, values) for child in children)
    if layer == "Linear":
        inputs = get_argument("in_features", 0)
        outputs = get_argument("out_features", 1)
        return inputs * outputs + outputs * get_argument("bias", 2, True)
    if layer == "Embedding":
        return get_argument("num_embeddings", 0) * get_argument("embedding_dim", 1)
    if layer in {"Conv1d", "Conv2d", "Conv3d"}:
        inputs = get_argument("in_channels", 0)
        outputs = get_argument("out_channels", 1)
        kernel = get_argument("kernel_size", 2)
        groups = get_argument("groups", 6, 1)
        area = prod(kernel) if isinstance(kernel, tuple) else prod([kernel] * int(layer[-2]))
        return (inputs // groups) * outputs * area + outputs * get_argument("bias", 7, True)
    if layer in {"BatchNorm1d", "BatchNorm2d", "BatchNorm3d"}:
        return 2 * get_argument("num_features", 0) * get_argument("affine", 3, True)
    raise ValueError(f"Unsupported layer {layer}.")


def _class_params(model):
    init = next(
        (item for item in model.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"),
        None,
    )
    if init is None:
        raise ValueError("No constructor found.")
    arguments = init.args.posonlyargs + init.args.args
    values = {
        argument.arg: _literal(default, {})
        for argument, default in zip(arguments[-len(init.args.defaults):], init.args.defaults)
    }
    values.update(
        (argument.arg, _literal(default, {}))
        for argument, default in zip(init.args.kwonlyargs, init.args.kw_defaults)
        if default is not None
    )
    layers = {}
    for statement in init.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
        elif isinstance(statement, ast.AnnAssign):
            target = statement.target
        elif isinstance(statement, ast.Expr) and (
            isinstance(statement.value, ast.Constant)
            or (isinstance(statement.value, ast.Call) and ast.unparse(statement.value.func) == "super().__init__")
        ):
            continue
        else:
            raise ValueError("Constructor contains logic that needs runtime analysis.")

        if isinstance(target, ast.Name):
            values[target.id] = _literal(statement.value, values)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            if isinstance(statement.value, ast.Call):
                layers[target.attr] = _layer_params(statement.value, values)
            else:
                _literal(statement.value, values)
        else:
            raise ValueError("Unsupported constructor assignment.")

    if not layers or any(type(count) is not int or count < 0 for count in layers.values()):
        raise ValueError("Could not determine layer sizes.")
    return sum(layers.values())


def count_model_params_from_source(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"total": None, "warning": "The uploaded Python file has a syntax error."}

    models = {
        node.name: node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(ast.unparse(base) in {"nn.Module", "torch.nn.Module", "Module"} for base in node.bases)
    }
    referenced = set(collect_trainable_modules(source).values()) & models.keys()
    selected = sorted(referenced or models.keys())
    breakdown = {}
    for name in selected:
        try:
            count = _class_params(models[name])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            breakdown[name] = {"status": "failed", "value": None}
        else:
            breakdown[name] = {"status": "ok", "value": count}

    if not selected:
        return {"total": None, "warning": "No PyTorch model classes detected."}
    if any(item["status"] == "failed" for item in breakdown.values()):
        return {"total": None, "breakdown": breakdown, "warning": "Some layer sizes require runtime information."}
    return {
        "total": sum(item["value"] for item in breakdown.values()),
        "breakdown": breakdown,
        "warning": "Estimated from layer declarations and constructor defaults.",
    }
