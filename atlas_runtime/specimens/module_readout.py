"""Measure an actually visited module when the model has no readable final output."""

from ..nodes.hooks import HookSession


class ModuleReadout:
    def __init__(self, model, path, visit, limit):
        if type(visit) is not int or visit < 1 or type(limit) is not int or limit < 1:
            raise ValueError("module_visit and max_modules must be positive integers")
        if path is not None:
            candidates = [(path, model.get_submodule(path))]
        else:
            leaves = [(name, m) for name, m in model.named_modules() if name and not list(m.children())]
            if not leaves:
                raise NotImplementedError("no interior module is exposed")
            count = min(limit, len(leaves))
            candidates = [leaves[i*(len(leaves)-1)//max(1, count-1)] for i in range(count)]
        self.candidates = candidates
        self.visit = visit
        self.selected = path
        self.description = dict(candidate_paths=[name for name, _ in candidates], visit=visit)

    def observe(self, model, args, project):
        hooks = HookSession()
        result = []
        counts = {}
        def on_output(name, output):
            counts[name] = counts.get(name, 0) + 1
            if result or counts[name] != self.visit:
                return
            try:
                reading = project(output)
            except (TypeError, ValueError):
                if self.selected is not None:
                    raise
                return
            self.selected = name
            self.description["selected"] = name
            result.append(reading)
        try:
            for name, module in self.candidates:
                if self.selected in (None, name):
                    hooks.forward(module, lambda m, args, out, key=name: on_output(key, out))
            model(**args)
        finally:
            hooks.remove()
        if not result:
            raise ValueError(f"no readable module at visit {self.visit} of the sampled paths")
        self.description.setdefault("reference_visits", counts)
        return result[0]
