"""Trainable decision-state residual shared by an LM's discussion and prose generation."""
from contextlib import contextmanager
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .creative_decision_study import encoded_prompt, file_digest


SYSTEM = "你和作者一起商量这本小说。依据前文说具体的人和事。"
ACCEPT = "就按这个处理，直接写小说正文。"
SCHEMA = "atlas.creative_state_adapter/1"


def discussion(public, question):
    return [{"role":"system","content":SYSTEM},
            {"role":"user","content":"前文\n"+"\n\n".join(public)+"\n\n"+question}]


def after_acceptance(public, question, choice):
    return discussion(public, question)+[{"role":"assistant","content":choice},{"role":"user","content":ACCEPT}]


def state_vector(model, tokenizer, public):
    """Read only the supplied published context. No answer, outline, book name or sibling state."""
    text="\n\n".join(public)
    if not text.strip():
        raise ValueError("at least one nonempty context passage is required")
    ids=tokenizer.encode(text,add_special_tokens=False)
    device=model.get_input_embeddings().weight.device
    with torch.no_grad():
        h=model.base_model(torch.tensor([ids],device=device),use_cache=False).last_hidden_state[0].float()
    return h.mean(0)


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+1.e-6)


class DecisionStateAdapter(nn.Module):
    """The same learned contextual state modulates all continuation positions in both modes."""

    def __init__(self, hidden_size, token_ids, center, rank=12, cap=4.0):
        super().__init__()
        if rank<=0 or cap<=0 or center.shape!=(hidden_size,):
            raise ValueError("invalid state adapter dimensions")
        ids=torch.as_tensor(token_ids,dtype=torch.long)
        if ids.ndim!=1 or not len(ids) or ids[0]<0 or not torch.all(ids[1:]>ids[:-1]):
            raise ValueError("edited rows must be distinct ascending token IDs")
        self.register_buffer("token_ids",ids.clone())
        self.register_buffer("center",center.detach().float().clone())
        self.context=nn.Linear(hidden_size,rank,bias=False)
        self.token=nn.Linear(hidden_size,rank,bias=False)
        self.output=nn.Linear(rank,len(ids),bias=False)
        nn.init.zeros_(self.output.weight)
        self.cap=float(cap)

    def forward(self, hidden, state):
        local=torch.tanh(self.token(rms(hidden.float())))
        phase=torch.tanh(self.context(rms(state.float()-self.center)))
        if phase.ndim==2 and local.ndim==3:
            phase=phase[:,None,:]
        residual=self.output(local+phase+local*phase)
        return self.cap*torch.tanh(residual/self.cap)

    @contextmanager
    def mounted(self, model, state):
        """Temporarily affect the ordinary full-vocabulary model.generate; no in-place weight writes."""
        if self.token_ids[-1].item()>=model.config.vocab_size:
            raise ValueError("the checkpoint does not contain all adapter token rows")
        def hook(_module,inputs,logits):
            change=self(inputs[0],state)
            return logits.float().index_add(-1,self.token_ids,change)
        handle=model.get_output_embeddings().register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def export(self,path,base_sha256):
        meta={"schema":SCHEMA,"checkpoint_sha256":base_sha256,"rank":str(self.token.out_features),"cap":str(self.cap)}
        path=Path(path)
        tmp=path.with_suffix(".tmp")
        save_file({k:v.detach().contiguous().cpu() for k,v in self.state_dict().items()},str(tmp),metadata=meta)
        tmp.replace(path)

    @classmethod
    def restore(cls,path,base_sha256):
        with safe_open(str(path),framework="pt",device="cpu") as f:
            meta=f.metadata()
            if meta["schema"]!=SCHEMA or meta["checkpoint_sha256"]!=base_sha256:
                raise ValueError("adapter and base checkpoint identities differ")
            values={k:f.get_tensor(k) for k in f.keys()}
        result=cls(values["center"].numel(),values["token_ids"],values["center"],int(meta["rank"]),float(meta["cap"]))
        result.load_state_dict(values)
        return result.eval()


def paired_loss(scores, temperature):
    """Rows are contexts, columns are decisions. Put the observed pairs on the diagonal."""
    if scores.shape[-2:]!=(2,2) or temperature<=0:
        raise ValueError("expected a 2×2 score matrix and a positive temperature")
    margins=torch.stack((scores[...,0,0]-scores[...,0,1],scores[...,1,1]-scores[...,1,0]),-1)
    interaction=margins.mean(-1)
    # The first term cancels response-specific constants. The second protects both decisions.
    return (F.softplus(-interaction/temperature)+F.softplus(-margins/temperature).mean(-1)).mean()*.5


@torch.inference_mode()
def generate(model, tokenizer, adapter, public, question, *, accepted=None, max_new=96, state=None):
    """Open discussion or actual prose after the supplied decision, never a forced candidate list."""
    if max_new<1:
        raise ValueError("max_new must be positive")
    messages=discussion(public,question) if accepted is None else after_acceptance(public,question,accepted)
    prefix=encoded_prompt(tokenizer,messages)
    device=model.get_input_embeddings().weight.device
    input_ids=torch.tensor([prefix],device=device)
    ends=list(dict.fromkeys([tokenizer.get_vocab().get("<|im_end|>",tokenizer.eos_token_id),tokenizer.eos_token_id]))
    from contextlib import nullcontext
    if adapter is not None and state is None:
        state=state_vector(model,tokenizer,public)
    with adapter.mounted(model,state) if adapter is not None else nullcontext():
        result=model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
             do_sample=False,max_new_tokens=max_new,use_cache=True,pad_token_id=tokenizer.eos_token_id,eos_token_id=ends)
    emitted=result[0,len(prefix):].tolist()
    for pos,t in enumerate(emitted):
        if t in ends:
            emitted=emitted[:pos]
            break
    return {"text":tokenizer.decode(emitted,skip_special_tokens=True),"ids":emitted}


def main():
    import argparse
    from transformers import AutoTokenizer
    from atlas_runtime.adapters import load
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--adapter",type=Path,required=True)
    cli.add_argument("--request",type=Path,required=True,help="JSON with public (array of original passages), question and optional accepted")
    cli.add_argument("--conversation",action="store_true",help="Write the prose after the model's actual discussion")
    cli.add_argument("--max-new",type=int,default=96)
    args=cli.parse_args()
    torch.set_num_threads(3)
    req=json.loads(args.request.read_bytes())
    if not isinstance(req["public"],list) or not all(isinstance(s,str) for s in req["public"]):
        raise ValueError("public must be an array of passages")
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    backend=load(str(args.model.resolve()),device="cpu",dtype=torch.bfloat16,local_files_only=True)
    model=backend.model.eval().requires_grad_(False)
    adapter=DecisionStateAdapter.restore(args.adapter,file_digest(args.model/"model.safetensors"))
    c=state_vector(model,tok,req["public"])
    def turn(choice):
        return generate(model,tok,adapter,req["public"],req["question"],accepted=choice,max_new=args.max_new,state=c)["text"]
    answer=turn(req.get("accepted"))
    if args.conversation and req.get("accepted") is None:
        print(json.dumps({"discussion":answer,"prose":turn(answer)},ensure_ascii=False))
    else:
        print(answer)


if __name__=="__main__":
    main()
