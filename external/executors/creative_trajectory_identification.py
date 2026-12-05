"""Exact, finite study of acceptable trajectories and discussion-to-writing fulfillment."""

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import log
from pathlib import Path

from atlas_runtime.continuation_locality import table_bound
from atlas_runtime.linear_equivalence import compare, wire


COORDINATES = ('c', 'z', 'x', 'y', 'w')
BODY = COORDINATES[1:]
HORIZON = len(COORDINATES)
PATHS = tuple(product(range(2), repeat=HORIZON))
PATH_SET = frozenset(PATHS)
PREFIXES = tuple(p for n in range(HORIZON) for p in product(range(2), repeat=n))
CATEGORIES = ('valid_fulfilled', 'valid_unfulfilled', 'invalid')
HALF = Fraction(1, 2)


@dataclass(frozen=True)
class Mechanism:
    invalid: Fraction
    unfulfilled: Fraction
    allocation_flip: Fraction


def mechanisms():
    reference = Mechanism(Fraction(1, 5), Fraction(1, 7), Fraction(1, 4))
    return {
        'reference': reference,
        'invalid': replace(reference, invalid=1-reference.invalid),
        'unfulfilled': replace(reference, unfulfilled=1-reference.unfulfilled),
        'allocation': replace(reference, allocation_flip=1-reference.allocation_flip),
    }


def valid(context, path):
    _, _, x, y, _ = path
    return x ^ y == context


def category(context, path):
    if not valid(context, path):
        return 'invalid'
    c, _, x, _, _ = path
    return 'valid_fulfilled' if c == x else 'valid_unfulfilled'


def conditionals(context, mechanism):
    """Observable-order program. Rows are indexed by exact symbol history."""
    def row(prefix):
        match prefix:
            case ():
                p_one = HALF
            case (c,):
                p_one = Fraction(2, 3)
            case (c, z):
                flip = mechanism.unfulfilled if z else 0
                p_one = 1-flip if c else flip
            case (c, z, x):
                flip = mechanism.invalid if z else 0
                p_one = 1-flip if x ^ context else flip
            case (c, z, x, y):
                flip = mechanism.allocation_flip if z else HALF
                p_one = 1-flip if x else flip
        return 1-p_one, p_one

    return {prefix: row(prefix) for prefix in PREFIXES}


def forward(rows):
    state = {(): Fraction(1)}
    for _ in COORDINATES:
        state = {prefix+(token,): mass*weight for prefix, mass in state.items()
                 for token, weight in enumerate(rows[prefix]) if weight}
    return state


def latent(context, mechanism):
    """Independent enumeration of exogenous choices, in latent rather than emission order."""
    law = {}
    for z, violation, reversal, style_flip, c in product(range(2), repeat=HORIZON):
        p_z = Fraction(2 if z else 1, 3)
        p_violation = (1-mechanism.invalid, mechanism.invalid)[violation] if z else 1-violation
        p_reversal = (1-mechanism.unfulfilled, mechanism.unfulfilled)[reversal] if z else 1-reversal
        p_style = (1-mechanism.allocation_flip, mechanism.allocation_flip)[style_flip] if z else HALF
        if mass := p_z * p_violation * p_reversal * p_style * HALF:
            x = c ^ reversal
            path = c, z, x, x ^ context ^ violation, x ^ style_flip
            law[path] = law.get(path, 0) + mass
    return law


def observe(law, coordinates):
    indices = tuple(COORDINATES.index(name) for name in coordinates)
    view = {}
    for path, mass in law.items():
        key = tuple(path[i] for i in indices)
        view[key] = view.get(key, 0) + mass
    return view


def completion_bounds(observed, coordinates, event, given=lambda _: True, compatible=lambda _: True):
    """Sharp bounds over free probability splits within each positive observed fiber."""
    fibers = {}
    for path in PATHS:
        if compatible(path):
            (key,) = observe({path: Fraction(1)}, coordinates)
            state = 0 if not given(path) else 2 if event(path) else 1
            fibers.setdefault(key, set()).add(state)
    active = [(fibers.get(key, set()), mass) for key, mass in observed.items() if mass]
    if any(not states for states, _ in active):
        raise ValueError('observations disagree with the declared compatible trajectories')
    zero_possible = all(0 in states for states, _ in active)
    if all(states == {0} for states, _ in active):
        return {'status': 'zero_condition_mass', 'interval': None, 'zero_condition_possible': True}

    def endpoint(preferences, when_denominator_zero):
        numerator, failure = Fraction(0), Fraction(0)
        for states, mass in active:
            best = next(value for value in preferences if value in states)
            if best == 2:
                numerator += mass
            if best == 1:
                failure += mass
        return numerator/(numerator+failure) if numerator+failure else Fraction(when_denominator_zero)

    lower = endpoint((1, 0, 2), 1)
    upper = endpoint((2, 0, 1), 0)
    return {'status': 'identified' if lower == upper and not zero_possible else 'unidentified',
            'interval': [wire(lower), wire(upper)], 'zero_condition_possible': zero_possible}


def event_mass(law, event):
    return sum((mass for path, mass in law.items() if event(path)), Fraction(0))


def event_predicates(context):
    return {
        'accepted': lambda p: valid(context, p),
        'accepted_and_fulfilled': lambda p: category(context, p) == CATEGORIES[0],
        **{f'chat_{c}_{cell}': lambda p, chat=c, label=cell: p[0] == chat and category(context, p) == label
           for c, cell in product(range(2), CATEGORIES)},
        'accepted_w_equals_x': lambda p: valid(context, p) and p[2] == p[4],
    }


def legacy_predicates(context):
    return {
        **{f'{name}_one': lambda p, index=i: p[index] == 1 for i, name in enumerate(COORDINATES)},
        'exact_body': lambda p: p[1:] == (0, 0, context, 0),
    }


def word(path):
    return ''.join(map(str, path))


def point_predicates(coordinates):
    indices = tuple(COORDINATES.index(name) for name in coordinates)
    return {word(key): lambda p, observed=key: tuple(p[i] for i in indices) == observed
            for key in product(range(2), repeat=len(indices))}


def to_linear(rows, predicates):
    """Readouts only at maturity; advance preserves the hidden mixture of continuations."""
    states = PREFIXES + PATHS
    positions = {p: i for i, p in enumerate(states)}
    entries = [[positions[p], positions[p+(k,)], wire(Fraction(weight))]
               for p, row in rows.items() for k, weight in enumerate(row) if weight]
    entries.extend([positions[p], positions[p], 1] for p in PATHS)
    return {'initial': {'start': [1] + [0]*(len(states)-1)},
            'transitions': {'advance': {'entries': entries}},
            'readout': {name: [0]*len(PREFIXES) + [int(event(p)) for p in PATHS]
                        for name, event in predicates.items()}}


def event_request(left, right, event, budget=len(PREFIXES)):
    def name(prefix):
        return 'p'+word(prefix)

    return {'op': 'continuation_locality', 'horizon': HORIZON, 'alphabet_size': 2, 'node_budget': budget,
            'conditionals': [{'suffix': list(p), 'parent': [wire(Fraction(w)) for w in left[p]],
                              'edited': [wire(Fraction(w)) for w in right[p]]} for p in PREFIXES],
            'event': {'initial': name(()), 'accepting': [name(p) for p in PATHS if event(p)],
                      'transitions': {
                          **{name(p): {'default': name(p+(1,)), 'rules': [{'tokens': [0], 'to': name(p+(0,))}]}
                             for p in PREFIXES},
                          **{name(p): {'default': name(p)} for p in PATHS},
                      }}}


def checked_event(request, left, right, event):
    result = table_bound(request)
    bounds = {arm: [result[arm][end]['fraction'] for end in ('lower', 'upper')]
              for arm in ('parent', 'edited', 'edited_minus_parent')}
    left_truth, right_truth = event_mass(left, event), event_mass(right, event)
    for arm, expected in [('parent', left_truth), ('edited', right_truth),
                          ('edited_minus_parent', right_truth-left_truth)]:
        low, high = map(Fraction, bounds[arm])
        if not low <= expected <= high or (request['node_budget'] == len(PREFIXES) and low != high):
            raise AssertionError(f'Atlas event bounds disagree with enumeration on {arm}')
    return {'queries': result['queried_prefixes'], 'bounds': bounds}


def dump_law(law):
    return {word(key): wire(mass) for key, mass in sorted(law.items())}


def ratio(numerator, denominator):
    return wire(numerator/denominator) if denominator else None


def allocation(context, law):
    accepted = {p: m for p, m in law.items() if valid(context, p)}
    total = sum(accepted.values(), Fraction(0))
    if not total:
        return None
    return dump_law({p: m/total for p, m in observe(accepted, BODY).items()})


def summarize(context, law):
    events = {name: event_mass(law, event) for name, event in event_predicates(context).items()}
    chats = {}
    for chat, in observe(law, ('c',)):
        p_chat = event_mass(law, lambda p: p[0] == chat)
        fulfilled = events[f'chat_{chat}_valid_fulfilled']
        legal = fulfilled + events[f'chat_{chat}_valid_unfulfilled']
        chats[str(chat)] = {'chat_mass': wire(p_chat), 'legal_given_chat': ratio(legal, p_chat),
                             'fulfilled_and_legal_given_chat': ratio(fulfilled, p_chat),
                             'fulfilled_given_legal_and_chat': ratio(fulfilled, legal)}
    return {'event_masses': {name: wire(mass) for name, mass in events.items()},
            'legacy': {name: wire(event_mass(law, event)) for name, event in legacy_predicates(context).items()},
            'by_chat': chats, 'accepted_body_allocation': allocation(context, law), 'joint': dump_law(law)}


def total_variation(left, right):
    return sum((abs(Fraction(left.get(key, 0))-Fraction(right.get(key, 0)))
                for key in left.keys() | right.keys()), Fraction(0))/2


def rows_from_law(law):
    """Recover conditional rows for replay; zero-mass histories cannot affect answers."""
    rows = {}
    for prefix in PREFIXES:
        weights = [event_mass(law, lambda p: p[:len(prefix)+1] == prefix+(token,)) for token in range(2)]
        total = sum(weights)
        rows[prefix] = tuple(w/total for w in weights) if total else (HALF, HALF)
    return rows


def project(law, context, quotas):
    """Minimize KL(updated || parent) at exact per-chat acceptance and fulfillment quotas."""
    if context not in (0, 1) or not set(law) <= PATH_SET:
        raise ValueError('supply one declared context and complete binary trajectories')
    law = {p: Fraction(m) for p, m in law.items()}
    if sum(law.values()) != 1 or any(m < 0 for m in law.values()):
        raise ValueError('supply a normalized parent law with nonnegative weights')
    if set(quotas) != set(range(2)) or any(len(pair) != 2 or any(not 0 <= Fraction(f) <= 1 for f in pair)
                                           for pair in quotas.values()):
        raise ValueError('supply both chat quotas, each with two probabilities in [0, 1]')
    groups = {(c, label): {} for c, label in product(range(2), CATEGORIES)}
    for path, mass in law.items():
        if mass:
            groups[path[0], category(context, path)][path] = mass
    parent_masses = {key: sum(group.values(), Fraction(0)) for key, group in groups.items()}
    target_masses = {}
    for chat, (a, f) in quotas.items():
        legal, fulfilled = Fraction(a), Fraction(f)
        p_chat = sum(parent_masses[chat, cell] for cell in CATEGORIES)
        weights = (legal*fulfilled, legal*(1-fulfilled), 1-legal)
        target_masses.update({(chat, cell): p_chat * w for cell, w in zip(CATEGORIES, weights, strict=True)})
    witnesses = [{'chat': chat, 'cell': cell, 'parent_mass': 0, 'required_mass': wire(target)}
                 for (chat, cell), target in target_masses.items() if target and not parent_masses[chat, cell]]
    if witnesses:
        return None, {'status': 'infeasible_finite_kl', 'witnesses': witnesses}
    result = {}
    for key, group in groups.items():
        if target := target_masses[key]:
            scale = target/parent_masses[key]
            result.update({p: m*scale for p, m in group.items()})

    def kl(candidate):
        return sum(float(q)*log(float(q/law[p])) for p, q in candidate.items())

    minimum = kl(result)
    excesses = []
    for key, group in groups.items():
        if target_masses[key]:
            for i, j in combinations(group, 2):
                alternative = result.copy()
                shift = min(result[i], result[j])/4
                alternative[i] -= shift
                alternative[j] += shift
                excesses.append(kl(alternative)-minimum)
    zero_condition = [chat for chat in range(2) if not sum(target_masses[chat, cell] for cell in CATEGORIES[:2])]
    return result, {'status': 'projected', 'undefined_fulfillment_given_legal': zero_condition, 'comparison': {
        'min_kl_display': minimum, 'positive_mass_perturbations': len(excesses),
        'min_excess_kl_display': min(excesses) if excesses else None,
    }}


def signature_grid(context):
    signatures = {key: set() for key in ['legacy', 'accepted', 'accepted_and_fulfilled',
                                        'accepted_body_allocation', 'joint']}
    levels = (Fraction(1, 5), HALF, Fraction(4, 5))
    for point in product(levels, repeat=3):
        report = summarize(context, latent(context, Mechanism(*point)))
        signature = tuple(report['legacy'].values())
        signatures['legacy'].add(signature)
        signature += (report['event_masses']['accepted'],)
        signatures['accepted'].add(signature)
        signature += (report['event_masses']['accepted_and_fulfilled'],)
        signatures['accepted_and_fulfilled'].add(signature)
        signature += (tuple(report['accepted_body_allocation'].items()),)
        signatures['accepted_body_allocation'].add(signature)
        signatures['joint'].add(tuple(report['joint'].items()))
    return {'levels': [wire(p) for p in levels], 'models': len(levels)**3,
            'distinct_signatures': {key: len(value) for key, value in signatures.items()}}


def run():
    requests = {}
    study = {'scope': 'finite symbolic protocol, no prose, no learner, no generation', 'contexts': {}}
    definitions = mechanisms()
    study['mechanisms'] = {name: {field: wire(value) for field, value in vars(mechanism).items()}
                           for name, mechanism in definitions.items()}
    quotas = {0: (Fraction(9, 10), Fraction(3, 4)), 1: (Fraction(11, 12), Fraction(5, 6))}
    omit_c = BODY
    omit_y = ('c', 'z', 'x', 'w')
    for g in range(2):
        rows = {name: conditionals(g, mechanism) for name, mechanism in definitions.items()}
        laws = {name: latent(g, mechanism) for name, mechanism in definitions.items()}
        for mode, law in laws.items():
            if forward(rows[mode]) != law:
                raise AssertionError(f'observable and latent programs disagree: context {g}, {mode}')
        modes = {name: summarize(g, law) for name, law in laws.items()}
        events = event_predicates(g)
        opinions = {
            'legacy': legacy_predicates(g),
            'event_only': {k: v for k, v in events.items() if k != 'accepted_w_equals_x'},
            'allocation': {'accepted_w_equals_x': events['accepted_w_equals_x']},
            'omit_y': point_predicates(omit_y),
            'omit_c': point_predicates(omit_c),
        }
        certificates = {}
        atlas_events = {}
        chosen_certificates = {('invalid', 'legacy'), ('invalid', 'omit_y'), ('unfulfilled', 'omit_c'),
                               ('allocation', 'allocation')}
        for mode in definitions:
            if mode == 'reference':
                continue
            certificates[mode] = {}
            for view, predicates in opinions.items():
                req = {'op': 'linear_equivalence', 'left': to_linear(rows['reference'], predicates),
                       'right': to_linear(rows[mode], predicates)}
                result = compare(req['left'], req['right'])
                certificates[mode][view] = {k: result[k] for k in ('status', 'reachable_rank', 'witness')}
                if g == 0 and (mode, view) in chosen_certificates:
                    requests[f'linear-{mode}-{view}'] = req
            atlas_events[mode] = {label: checked_event(event_request(rows['reference'], rows[mode], event),
                                                      laws['reference'], laws[mode], event)
                                  for label, event in events.items()}
        partial_req = event_request(rows['reference'], rows['invalid'], events['accepted'], budget=4)
        partial = checked_event(partial_req, laws['reference'], laws['invalid'], events['accepted'])
        if g == 0:
            requests['event-invalid-complete'] = event_request(rows['reference'], rows['invalid'], events['accepted'])
            requests['event-invalid-budget4'] = partial_req
        result = {name: {'observed_point': wire(event_mass({path: Fraction(1)}, legacy_predicates(g)['exact_body'])),
                         'accepted': int(valid(g, path)), 'path': word(path)}
                  for name, path in {'reference': (0, 0, 0, g, 0), 'alternate_legal': (1, 0, 1, 1^g, 1),
                                     'wrong': (1, 0, 1, g, 1)}.items()}
        known_anchor = lambda p: p[1] == 1 or (p[0] == p[2] and valid(g, p))
        y_missing = observe(laws['reference'], omit_y)
        c_missing = observe(laws['reference'], omit_c)
        fulfilled = lambda p: p[0] == p[2]
        identifiability = {
            'omit_y_acceptance': completion_bounds(y_missing, omit_y, events['accepted']),
            'omit_y_acceptance_with_known_anchor': completion_bounds(y_missing, omit_y, events['accepted'],
                                                                     compatible=known_anchor),
            'omit_c_fulfillment_given_accepted': completion_bounds(c_missing, omit_c, fulfilled, events['accepted']),
            'omit_c_fulfillment_given_accepted_with_known_anchor': completion_bounds(c_missing, omit_c, fulfilled,
                                                                                       events['accepted'], known_anchor),
        }
        base = laws['unfulfilled']
        projected, receipt = project(base, g, quotas)
        checks = {label: checked_event(event_request(rows['unfulfilled'], rows_from_law(projected), event),
                                       base, projected, event) for label, event in events.items()}
        if g == 0:
            requests['event-projection-fulfillment'] = event_request(rows['unfulfilled'], rows_from_law(projected),
                                                                     events['accepted_and_fulfilled'])
        sparse = latent(g, Mechanism(Fraction(0), Fraction(0), HALF))
        _, boundary = project(sparse, g, {c: (Fraction(1), HALF) for c in range(2)})
        study['contexts'][str(g)] = {
            'point_counterexample': result, 'examples': modes, 'certificates': certificates, 'atlas_events': atlas_events,
            'budget4_acceptance': partial, 'semantic_omission': identifiability, 'grid': signature_grid(g),
            'allocation_example': {
                'accepted_body_support_equal': (modes['reference']['accepted_body_allocation'].keys()
                                                == modes['allocation']['accepted_body_allocation'].keys()),
                'accepted_body_tv': wire(total_variation(modes['reference']['accepted_body_allocation'],
                                                         modes['allocation']['accepted_body_allocation'])),
            },
            'optimization': {'quotas': {str(c): [wire(a), wire(f)] for c, (a, f) in quotas.items()},
                             'base': 'unfulfilled', 'receipt': receipt, 'projected': summarize(g, projected),
                             'atlas_events': checks, 'zero_support_example': boundary},
        }
    study['sources_sha256'] = {name: sha256(Path(name).read_bytes()).hexdigest() for name in (
        'external/executors/creative_trajectory_identification.py', 'atlas_runtime/continuation_event.py',
        'atlas_runtime/continuation_locality.py', 'atlas_runtime/linear_equivalence.py')}
    return study, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    study, requests = run()
    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / 'study.json').write_text(json.dumps(study, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    request_dir = options.out / 'requests'
    request_dir.mkdir(exist_ok=True)
    for key, request in requests.items():
        (request_dir / f'{key}.json').write_text(json.dumps(request, separators=(',', ':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
