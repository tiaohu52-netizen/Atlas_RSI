"""Purity witness for the stock GPT-Neo CPU eager evaluation path."""


def prepare(loaded, *, device):
    model = loaded.model
    if (type(model).__module__ != "transformers.models.gpt_neo.modeling_gpt_neo"
            or (getattr(loaded, "meta", {}) or {}).get("patched")):
        return None
    import torch
    from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoForCausalLM

    if type(model) is not GPTNeoForCausalLM or torch.device(device).type != "cpu":
        return None
    forwards = tuple((name, layer.forward) for name, layer in model.named_modules())

    def current():
        if tuple((name, layer.forward) for name, layer in model.named_modules()) != forwards:
            return {"pure": False, "reason": "stock forward bindings were replaced"}
        if any(isinstance(layer, torch.nn.Embedding) and layer.max_norm is not None
               for layer in model.modules()):
            return {"pure": False, "reason": "embedding forward renormalizes its resident weights"}
        if model.config._attn_implementation != "eager":
            return None
        return {"pure": True, "revision": "transformers.GPTNeoForCausalLM/cpu-eager/1",
                "scope": "stock GPT-Neo CPU eager evaluation without existing KV state",
                "basis": "request-local forward state and TinyStories-1M byte-preserving replay"}

    return current
