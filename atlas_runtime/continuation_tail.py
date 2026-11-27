"""Two-step TV: enumerate large overlap branches and sample the remaining exact mixture."""
from bisect import bisect_right
from collections import Counter
from decimal import Decimal, localcontext, ROUND_CEILING
from fractions import Fraction
from heapq import nlargest
from itertools import accumulate
import random
import secrets

from .continuation_locality import _lattice, _ratio


def _confidence_radius(variance, n, alpha):
    # Maurer & Pontil, theorem 4 applied to Y and 1-Y, Bonferroni alpha/2.
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.rounding = ROUND_CEILING
        log = (Decimal(4)*alpha.denominator/alpha.numerator).ln().next_plus()
        var = Decimal(variance.numerator)/variance.denominator
        radius = (2*var*log/n).sqrt().next_plus() + 7*log/(3*(n-1))
        return Fraction(radius)


def estimate(read_pair, *, probability_bits, stop_ids, top_count, samples, alpha, seed=None, tickets=None):
    if (type(top_count) is not int or top_count<0 or type(samples) is not int or samples<2
            or type(probability_bits) is not int or probability_bits<1):
        raise ValueError("supply nonnegative enumerated count, at least two draws and positive lattice precision")
    alpha=Fraction(alpha)
    if not 0<alpha<1:
        raise ValueError("alpha must lie between zero and one")
    if tickets is not None and seed is not None:
        raise ValueError("choose supplied draws or a random seed")
    grid=1<<probability_bits
    pa,qa=read_pair(())
    p,pe=_lattice(pa,grid)
    q,qe=_lattice(qa,grid)
    stops=set(stop_ids)
    if len(p)!=len(q) or any(type(i) is not int or not 0<=i<len(p) for i in stops):
        raise ValueError("use the same ordered output alphabet and valid stops")
    mass=[min(a,b) for a,b in zip(p,q)]
    base=(grid-sum(mass))*grid
    active=[i for i,w in enumerate(mass) if w and i not in stops]
    top=nlargest(top_count,active,key=mass.__getitem__)
    selected=set(top)
    rest=[i for i in active if i not in selected]
    cumulative=list(accumulate(mass[i] for i in rest))
    total=cumulative[-1] if rest else 0

    def deficit(i):
        a,b=read_pair((i,))
        if len(a)!=len(p) or len(b)!=len(p):
            raise ValueError("conditional alphabet changed")
        left,_=_lattice(a,grid)
        right,_=_lattice(b,grid)
        return grid*mass[i]-sum(min(p[i]*x,q[i]*y) for x,y in zip(left,right))

    for i in top:
        base+=deficit(i)
    constant=Fraction(base,grid**2)
    # Every exact normalized row differs from cumulative floors by <1/grid per outcome.
    # Both second-step laws and both measured first-step laws are covered.
    rounding=Fraction(pe+qe+len(p),grid)
    observed={}
    draws=[]
    frequency=Counter()
    if total:
        if tickets is None:
            rng=secrets.SystemRandom() if seed is None else random.Random(seed)
            draws=[rng.randrange(total) for _ in range(samples)]
        else:
            draws=list(tickets)
            if len(draws)!=samples or any(type(t) is not int or not 0<=t<total for t in draws):
                raise ValueError("invalid replay tickets")
        frequency=Counter(rest[bisect_right(cumulative,t)] for t in draws)
        observed={i:deficit(i) for i in frequency}
    elif tickets:
        raise ValueError("an empty residual law has no draws")

    scale=Fraction(total,grid)
    known=constant+Fraction(sum(observed.values()),grid**2)
    remaining=total-sum(mass[i] for i in observed)
    exact_low=max(Fraction(0),known-rounding)
    exact_high=min(Fraction(1),known+Fraction(remaining,grid)+rounding)
    lower,upper=exact_low,exact_high
    estimate_value=constant
    if total:
        # Quantizing the bounded sample value downward moves its expectation by at most 1/grid.
        values={i:Fraction(d//mass[i],grid) for i,d in observed.items()}
        mean=sum(frequency[i]*x for i,x in values.items())/samples
        variance=sum(frequency[i]*(x-mean)**2 for i,x in values.items())/(samples-1)
        radius=_confidence_radius(variance,samples,alpha)
        estimate_value=constant+scale*mean
        lower=max(exact_low,constant+scale*max(Fraction(0),mean-radius)-rounding)
        upper=min(exact_high,constant+scale*min(Fraction(1),mean+radius+Fraction(1,grid))+rounding)
    # The exact interval holds for every set of tickets, even on a confidence failure.
    exact_interval=[_ratio(exact_low,-1),_ratio(exact_high,1)]
    statistical = None if lower>upper else [_ratio(lower,-1),_ratio(upper,1)]
    fresh = seed is None and tickets is None
    sampled_value=estimate_value
    if not remaining:
        statistical = exact_interval
        estimate_value=known
    return {"point_estimate":float(estimate_value),"sample_design_estimate":float(sampled_value),
            "all_positive_overlap_branches_read":not remaining,
            "point_discretization_error_at_most":float(rounding+(scale/grid if remaining else 0)),
            "deterministic_interval":exact_interval,
            "confidence_interval":statistical if fresh or not remaining else None,
            "interval_under_iid_design":statistical, "alpha":str(alpha), "samples":len(draws),
            "design":("fixed-count independent draws from unexpanded overlap" if fresh else
                      "supplied or seeded draws; an iid confidence interpretation requires independent selection"),
            "draw_source":("supplied tickets" if tickets is not None else "system randomness" if seed is None else "seeded PRNG"),
            "seed":seed,"tickets":draws,"ticket_modulus":total,
            "top_indices":top,"distinct_tail_indices":len(observed),"residual_lattice_mass":str(scale),
            "observed_tail_counts":dict(sorted(frequency.items())), "rounding_allowance":str(rounding)}
