import ast
import math
import re

from backend.parsers.module_collector import collect_trainable_modules


def extract_model_classes(text):
    """
    다양한 형태의 PyTorch 모델 선언을 robust하게 감지.
    - model = ClassName(...)
    - encoder = ClassName(...)
    - net = ClassName(...)
    - model = ClassName().to(...)
    - encoder = ClassName().cuda()
    """
    
    
    candidates = []

    # 1) 가장 일반적인 형태:   variable = ClassName(...)
    pattern_basic = r"([a-zA-Z_][\w]*)\s*=\s*([A-Z][A-Za-z0-9_]*)\s*\("
    for var, cls in re.findall(pattern_basic, text):
        candidates.append((var, cls))

    # 2) 체이닝 포함:   var = ClassName(...).to(...)
    pattern_chain = r"([a-zA-Z_][\w]*)\s*=\s*([A-Z][A-Za-z0-9_]*)\s*\([^)]*\)\s*\."
    for var, cls in re.findall(pattern_chain, text):
        candidates.append((var, cls))

    # 중복 제거
    seen = set()
    final = []
    for v, c in candidates:
        if (v, c) not in seen:
            seen.add((v, c))
            final.append((v, c))

    return final


_SETTING_NAMES = {
    "epochs": ("epochs", "num_epochs", "n_epochs", "train_epochs", "max_epochs"),
    "lr": ("lr", "learning_rate", "learn_rate"),
    "batch_size": ("batch_size", "train_batch_size", "bs"),
    "device": ("device",),
}
_OPTIMIZERS = {
    "Adadelta", "Adagrad", "Adam", "AdamW", "Adamax", "ASGD", "LBFGS",
    "NAdam", "RAdam", "RMSprop", "Rprop", "SGD", "SparseAdam",
}
_LOSSES = {
    "BCELoss", "BCEWithLogitsLoss", "CrossEntropyLoss", "CTCLoss", "HuberLoss",
    "KLDivLoss", "L1Loss", "MSELoss", "NLLLoss", "SmoothL1Loss",
    "binary_cross_entropy", "binary_cross_entropy_with_logits", "cross_entropy",
    "huber_loss", "l1_loss", "mse_loss", "nll_loss", "smooth_l1_loss",
}


class MLCodeParser(ast.NodeVisitor):
    """
    AST는 '값' + '학습 흐름 단서(training flow signals)'를 추출한다.
    Stage(pretrain/train/finetune) 판단은 하지 않으며,
    판단을 위한 신호를 LLM에 제공한다.
    """

    def __init__(self):
        self.summary = {
            "dataset": {},
            "model": {},
            "training": {
                "overall": {},
                "stages": {
                    "pretrain": {},
                    "train": {},
                    "finetune": {}
                }
            },
            "training_flow": {
                "has_training_loop": False,
                "loop_epoch_var": None,
                "has_backward": False,
                "has_optimizer_step": False,
                "has_model_train": False,
                "has_pretrained_load": False,
            }
        }

        self.variables = {}
        self.declared_settings = {}
        self.data_loader_batch_size = None

    # ---------------------------------------------------------
    # Utility
    # ---------------------------------------------------------
    def _resolve(self, value):
        if isinstance(value, ast.Constant):
            return value.value
        if isinstance(value, ast.Name):
            return self.variables.get(value.id)
        if isinstance(value, ast.Call) and self._call_name(value) == "device" and value.args:
            return self._resolve(value.args[0])
        if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Sub)):
            left, right = self._resolve(value.left), self._resolve(value.right)
            if type(left) is int and type(right) is int:
                return left + right if isinstance(value.op, ast.Add) else left - right
        return None
    
    def visit_ClassDef(self, node):

        class_name = node.name
        is_model_class = False

        # 상속 구조 디버깅
        for base in node.bases:
            if isinstance(base, ast.Attribute) and base.attr == "Module":
                is_model_class = True
            if isinstance(base, ast.Name) and base.id == "Module":
                is_model_class = True

        # __init__ 내부 확인
        for body_item in node.body:
            if isinstance(body_item, ast.FunctionDef) and body_item.name == "__init__":
                try:
                    text = ast.unparse(body_item)
                    if any(x in text for x in ["nn.Conv", "nn.Linear", "nn.BatchNorm"]):
                        is_model_class = True
                except:
                    pass

        if is_model_class:
            self.summary["model"]["name"] = class_name

        self.generic_visit(node)



    def _record_assignment(self, target, value):
        if not isinstance(target, ast.Name):
            return
        resolved = self._resolve(value)
        self.variables[target.id] = resolved
        for setting, names in _SETTING_NAMES.items():
            if target.id.lower() not in names:
                continue
            if setting == "device" and isinstance(resolved, str):
                self.declared_settings[setting] = resolved
            elif setting in ("epochs", "batch_size") and type(resolved) is int:
                self.declared_settings[setting] = resolved
            elif setting == "lr" and (type(resolved) is int or (type(resolved) is float and math.isfinite(resolved))):
                self.declared_settings[setting] = resolved

    def visit_Assign(self, node):
        for target in node.targets:
            self._record_assignment(target, node.value)

        if isinstance(node.value, ast.Call):
            name = self._call_name(node.value)
            if name and name not in _LOSSES and name not in _OPTIMIZERS:
                self.summary["model"]["name"] = name
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self._record_assignment(node.target, node.value)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        outer_variables = self.variables
        positional_args = node.args.posonlyargs + node.args.args
        defaults = {
            argument.arg: self._resolve(default)
            for argument, default in zip(reversed(positional_args), reversed(node.args.defaults))
        }
        defaults.update(
            (argument.arg, self._resolve(default))
            for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
        )
        self.variables = {
            **outer_variables,
            **{argument.arg: defaults.get(argument.arg) for argument in positional_args + node.args.kwonlyargs},
        }
        try:
            for statement in node.body:
                self.visit(statement)
        finally:
            self.variables = outer_variables

    visit_AsyncFunctionDef = visit_FunctionDef

    @staticmethod
    def _call_name(node):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None

    def visit_Call(self, node):
        name = self._call_name(node)
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        overall = self.summary["training"]["overall"]

        if name in _OPTIMIZERS:
            overall["optimizer"] = name
            # Most optimizers accept the learning rate immediately after parameters.
            lr = self._resolve(keywords.get("lr", node.args[1] if len(node.args) > 1 else None))
            if type(lr) is int or (type(lr) is float and math.isfinite(lr)):
                overall["lr"] = lr
        elif name in _LOSSES:
            overall["loss"] = name
        elif name == "DataLoader":
            batch_size = self._resolve(
                keywords.get("batch_size", node.args[1] if len(node.args) > 1 else None)
            )
            if type(batch_size) is int and self.data_loader_batch_size is None:
                self.data_loader_batch_size = batch_size

        # ---------- backward() detection ----------
        try:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "backward":
                self.summary["training_flow"]["has_backward"] = True
        except:
            pass

        # ---------- optimizer.step() detection ----------
        try:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "step":
                self.summary["training_flow"]["has_optimizer_step"] = True
        except:
            pass

        # ---------- model.train() detection ----------
        try:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "train":
                self.summary["training_flow"]["has_model_train"] = True
        except:
            pass

        # ---------- pretrained model load detection ----------
        try:
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in ["load_state_dict", "load_weights"]:
                    self.summary["training_flow"]["has_pretrained_load"] = True
        except:
            pass

        # torch.load(...)
        try:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    self.summary["training_flow"]["has_pretrained_load"] = True
        except:
            pass

        self.generic_visit(node)

    def visit_For(self, node):
        if isinstance(node.iter, ast.Call) and self._call_name(node.iter) == "range":
            target_name = node.target.id.lower() if isinstance(node.target, ast.Name) else ""
            epoch_names = _SETTING_NAMES["epochs"]
            uses_epoch_setting = any(
                isinstance(arg, ast.Name) and arg.id.lower() in epoch_names
                for arg in ast.walk(node.iter)
            )
            if target_name in ("epoch", "epoch_idx", "epoch_index") or uses_epoch_setting:
                flow = self.summary["training_flow"]
                flow["has_training_loop"] = True
                flow["loop_epoch_var"] = target_name or None
                bounds = [self._resolve(arg) for arg in node.iter.args]
                if 1 <= len(bounds) <= 3 and all(type(value) is int for value in bounds):
                    try:
                        self.summary["training"]["overall"]["epochs"] = len(range(*bounds))
                    except (ValueError, OverflowError):
                        pass
        self.generic_visit(node)

    def analyze_training(self, src):
        self.visit(ast.parse(src))
        overall = self.summary["training"]["overall"]
        for key, value in self.declared_settings.items():
            overall.setdefault(key, value)
        if self.data_loader_batch_size is not None:
            overall.setdefault("batch_size", self.data_loader_batch_size)

    def parse(self, src):
        self.analyze_training(src)

        debug_logs = []

        # =======================================================
        # 1) AST 기반 모델 정보 (MLCodeParser가 찾은 것)
        # =======================================================
        ast_model_name = self.summary.get("model", {}).get("class_name")
        debug_logs.append(f"[AST] detected model class: {ast_model_name}")

        # =======================================================
        # 2) 정규식 기반 탐색
        # =======================================================
        model_vars = extract_model_classes(src)
        debug_logs.append(f"[Regex] model_vars found: {model_vars}")

        if model_vars:
            var, cls = model_vars[-1]
            self.summary.setdefault("model", {})
            self.summary["model"]["class_name"] = cls
            self.summary["model"]["variable_name"] = var
            self.summary["model"]["all_detected_models"] = [
                {"var": v, "class": c} for v, c in model_vars
            ]
            debug_logs.append(f"[Regex] final chosen class: {cls}")

        else:
            debug_logs.append("[Regex] no model vars detected → fallback to LLM")

            # =======================================================
            # 3) LLM 기반 추출
            # =======================================================
            from backend.llm.model_name_extractor import llm_extract_model_class
            llm_res = llm_extract_model_class(src)
            debug_logs.append(f"[LLM] extraction result: {llm_res}")

            if llm_res.get("model_class"):
                self.summary.setdefault("model", {})
                self.summary["model"]["class_name"] = llm_res["model_class"]
                self.summary["model"]["llm_verified"] = True
                self.summary["model"]["llm_reason"] = llm_res.get("reason")
                debug_logs.append(f"[LLM] LLM final class: {llm_res['model_class']}")
            else:
                debug_logs.append("[LLM] no model extracted")

        # =======================================================
        # Save debug logs so Streamlit sees it
        # =======================================================
        self.summary["debug_model_parser"] = debug_logs

        modules = collect_trainable_modules(src)
        self.summary["model"]["trainable_modules"] = modules

        return self.summary


def summarize_code(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        src = f.read()

    parser = MLCodeParser()
    return parser.parse(src)
