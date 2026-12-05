"""Exact joint trajectory bounds and KL projection for caller-defined groups."""

from fractions import Fraction


def project_groups(law, membership, quotas):
    """Return the minimum D_KL(updated || law) and a receipt, when identified.

    `law` maps (choice, trajectory) to normalized nonnegative rational mass.
    `quotas` maps each constrained choice to its complete group distribution.
    `membership` maps a constrained path to its nonempty possible group set.
    Use a singleton for settled evidence, or None for every declared group.
    Choices outside `quotas` keep their original law. Each choice's total mass
    is fixed, and the constraints are conditional on the choice. Bounds are
    sharp for each group under free assignment among pathwise possibilities.
    """
    parent = {path: Fraction(mass) for path, mass in law.items()}
    if any(mass < 0 for mass in parent.values()) or sum(parent.values()) != 1:
        raise ValueError('a normalized nonnegative joint law is required')
    targets = {c: {j: Fraction(q) for j, q in row.items()} for c, row in quotas.items()}
    if any(sum(row.values()) != 1 or any(q < 0 for q in row.values()) for row in targets.values()):
        raise ValueError('each constrained choice requires normalized nonnegative group quotas')

    other_paths = {}
    selected = {c: {} for c in targets}
    for path, mass in parent.items():
        if not mass:
            continue
        c, _ = path
        if c in selected:
            selected[c][path] = mass
        else:
            other_paths[path] = mass

    reads = {}
    witnesses = []
    ambiguous = []
    zero_condition = []
    updated = other_paths.copy()
    for c, row in targets.items():
        paths = selected[c]
        p_c = sum(paths.values(), Fraction(0))
        if not p_c:
            zero_condition.append(c)
        definite = {j: {} for j in row}
        possible_mass = dict.fromkeys(row, Fraction(0))
        for path, mass in paths.items():
            possible = membership.get(path)
            labels = set(row) if possible is None else set(possible)
            if not labels or not labels <= row.keys():
                raise ValueError(f'possible groups must be declared for path {path!r}')
            for j in labels:
                possible_mass[j] += mass
            if len(labels) == 1:
                definite[next(iter(labels))][path] = mass
            else:
                ambiguous.append(path)

        group_reads = {}
        for j, q in row.items():
            lower = sum(definite[j].values(), Fraction(0))
            upper = possible_mass[j]
            required = p_c*q
            group_reads[j] = {'required_mass': required, 'parent_mass_bounds': [lower, upper],
                              'conditional_bounds': [lower/p_c, upper/p_c] if p_c else None}
            if required and not upper:
                witnesses.append({'choice': c, 'group': j, 'parent_upper_mass': upper, 'required_mass': required})
            if required and lower == upper and lower:
                scale = required/lower
                updated.update({path: mass*scale for path, mass in definite[j].items()})
        reads[c] = {'parent_choice_mass': p_c, 'groups': group_reads}

    if witnesses:
        status = 'infeasible_finite_kl'
    elif zero_condition:
        status = 'undefined_choice_condition'
    elif ambiguous:
        status = 'unidentified_group_membership'
    else:
        status = 'projected'
    return updated if status == 'projected' else None, {
        'status': status, 'choices': reads, 'ambiguous_trajectories': ambiguous,
        'zero_mass_choices': zero_condition, 'zero_support_witnesses': witnesses,
    }
