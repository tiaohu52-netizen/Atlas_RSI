"""Evaluate a data-defined Boolean expression on information available before the next token."""
from collections import deque


def _tokens(seq):
    return isinstance(seq,(list,tuple)) and all(type(v) is int and v>=0 for v in seq)


def validate(policy):
    if (not isinstance(policy,dict) or set(policy)!={"rules"} or not isinstance(policy["rules"],list)
            or not all(isinstance(r,list) for r in policy["rules"])):
        raise ValueError("a prefix policy is an OR of lists of observable predicates")
    for clause in policy["rules"]:
        for atom in clause:
            if not isinstance(atom,dict):raise ValueError("invalid prefix predicate")
            if atom.get("kind")=="length":
                if set(atom)!={"kind","value"} or type(atom["value"]) is not int or atom["value"]<1:
                    raise ValueError("the prefix length must be a positive integer")
            elif (atom.get("kind") not in ("prefix","suffix","exact") or set(atom)!={"kind","tokens"}
                  or not _tokens(atom["tokens"]) or not atom["tokens"]):
                raise ValueError("token predicates require a nonempty sequence of token IDs")
    return policy


def _match_atom(atom,length,head,tail):
    kind=atom["kind"]
    if kind=="length":return length==atom["value"]
    tokens=atom["tokens"];n=len(tokens)
    if n>length or kind=="exact" and length!=n:return False
    source=tail if kind=="suffix" else head
    start=len(tail)-n if kind=="suffix" else 0
    return all(source[start+i]==token for i,token in enumerate(tokens))


def matches(policy,prefix_ids):
    """Choose the edit from the observable prefix alone."""
    validate(policy)
    if not _tokens(prefix_ids):raise ValueError("supply the observable prefix token IDs")
    return any(all(_match_atom(a,len(prefix_ids),prefix_ids,prefix_ids) for a in rule) for rule in policy["rules"])


def decisions(policy,token_stream):
    """Yield the decision before the next token, retaining only tested prefix/suffix lengths."""
    rules=validate(policy)["rules"]
    beginning=max((len(a["tokens"]) for c in rules for a in c if a["kind"] in ("exact","prefix")),default=0)
    ending=max((len(a["tokens"]) for c in rules for a in c if a["kind"]=="suffix"),default=0)
    head=[];tail=deque(maxlen=ending)
    for length,token in enumerate(token_stream,1):
        if type(token) is not int or token<0:raise ValueError("an observed token ID must be a nonnegative integer")
        if len(head)<beginning:head.append(token)
        if ending:tail.append(token)
        yield any(all(_match_atom(a,length,head,tail) for a in clause) for clause in rules)
