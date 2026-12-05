"""Score open-text proposed decisions with a mounted language adapter; no fixed decision vocabulary."""
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from .creative_decision_study import encoded_prompt
from .creative_state_operator import discussion, state_vector


@torch.inference_mode()
def score_routes(model, tokenizer, public, question, routes, *, adapter=None, prior_strength=0.0):
    if not public or not all(isinstance(x,str) and x.strip() for x in public):
        raise ValueError("public must contain the available original passages")
    if not routes or not all(isinstance(x,str) and x.strip() for x in routes):
        raise ValueError("supply nonempty natural-language decisions")
    if not 0<=prior_strength<=1:
        raise ValueError("prior_strength must lie in [0,1]")
    device=model.get_input_embeddings().weight.device
    sampled=state_vector(model,tokenizer,public) if adapter is not None else None

    def scores(context,state):
        prefix=encoded_prompt(tokenizer,discussion(context,question))
        values=[]
        with adapter.mounted(model,state) if adapter is not None else nullcontext():
            for text in routes:
                ids=tokenizer.encode(text,add_special_tokens=False)
                seq=torch.tensor([prefix+ids[:-1]],device=device)
                if len(prefix)+len(ids)>model.config.max_position_embeddings:
                    raise ValueError("context and decision exceed the checkpoint capacity")
                hidden=model.base_model(seq,use_cache=False).last_hidden_state[0,len(prefix)-1:]
                total=0.
                for pos in range(0,len(ids),24):
                    logits=model.get_output_embeddings()(hidden[pos:pos+24]).float()
                    total-=F.cross_entropy(logits,torch.tensor(ids[pos:pos+24],device=device),reduction="sum").item()
                values.append(total/len(ids))
        return values

    current=scores(public,sampled)
    neutral=scores([],adapter.center if adapter is not None else None) if prior_strength else [0.]*len(routes)
    return [value-prior_strength*prior for value,prior in zip(current,neutral)]
