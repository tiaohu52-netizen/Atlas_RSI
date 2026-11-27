import random
from fractions import Fraction as F

from atlas_runtime.linear_equivalence import LinearRepresentation, compare
from atlas_runtime.specimens.monomial_lift import (
    lift_affine_transition,
    lift_initial,
    lift_polynomial_transition,
    lift_readout,
    lift_transition,
    monomial_basis,
    wire_matrix,
    wire_value,
    wire_vector,
)


def matvec_row(state, matrix):
    return [sum(state[k] * matrix[k][j] for k in range(len(state))) for j in range(len(matrix[0]))]


def affine_step(state, matrix, offset):
    return [a + b for a, b in zip(matvec_row(state, matrix), offset)]


def eval_poly(poly, state):
    total = F(0)
    for mono, coeff in poly.items():
        term = F(coeff)
        for var, power in enumerate(mono):
            term *= state[var] ** power
        total += term
    return total


def rand_fraction(rng):
    return F(rng.randint(-5, 5), rng.randint(1, 6))


def rand_matrix(rng, dim):
    return [[rand_fraction(rng) for _ in range(dim)] for _ in range(dim)]


def matmul(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def inverse2(m):
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    assert det != 0
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]


def compose_poly_linear(poly, matrix):
    dim = len(matrix)
    out = {}
    for mono, coeff in poly.items():
        terms = {tuple([0] * dim): F(coeff)}
        for var, power in enumerate(mono):
            for _ in range(power):
                updated = {}
                for tmono, tcoeff in terms.items():
                    for k in range(dim):
                        entry = matrix[k][var]
                        if not entry:
                            continue
                        nmono = list(tmono)
                        nmono[k] += 1
                        nmono = tuple(nmono)
                        updated[nmono] = updated.get(nmono, F(0)) + tcoeff * entry
                terms = updated
        for tmono, tcoeff in terms.items():
            out[tmono] = out.get(tmono, F(0)) + tcoeff
    return {m: c for m, c in out.items() if c}


def build_affine_spec(matrix, offset, initial, poly, degree):
    dim = len(initial)
    return {
        "initial": {"start": wire_vector(lift_initial(initial, dim, degree))},
        "transitions": {"advance": wire_matrix(lift_affine_transition(matrix, offset, dim, degree))},
        "readout": {"y": wire_vector(lift_readout(poly, dim, degree))},
    }


def test_affine_lift_matches_direct_simulation():
    rng = random.Random(20261126)
    degree = 2
    for dim in (1, 2, 3):
        for _ in range(6):
            matrix = rand_matrix(rng, dim)
            offset = [rand_fraction(rng) for _ in range(dim)]
            initial = [rand_fraction(rng) for _ in range(dim)]
            poly = {mono: rand_fraction(rng) for mono in monomial_basis(dim, degree) if rng.random() < 0.5}
            lifted = lift_affine_transition(matrix, offset, dim, degree)
            assert lifted is not None
            read = lift_readout(poly, dim, degree)
            state = list(initial)
            vstate = lift_initial(initial, dim, degree)
            for _ in range(7):
                assert eval_poly(poly, state) == sum(v * c for v, c in zip(vstate, read))
                state = affine_step(state, matrix, offset)
                vstate = matvec_row(vstate, lifted)
                assert vstate == lift_initial(state, dim, degree)


def test_affine_lift_tracks_input_sequences_exactly():
    rng = random.Random(7)
    dim, degree = 2, 2
    matrix = rand_matrix(rng, dim)
    offset = [rand_fraction(rng) for _ in range(dim)]
    initial = [rand_fraction(rng) for _ in range(dim)]
    poly = {(2, 0): F(1), (1, 1): F(-1, 2), (0, 1): F(3), (0, 0): F(1, 7)}
    read = lift_readout(poly, dim, degree)
    inputs = [rand_fraction(rng) for _ in range(8)]
    state = list(initial)
    vstate = lift_initial(initial, dim, degree)
    for u in inputs:
        shifted = list(offset)
        shifted[0] += u
        state = affine_step(state, matrix, shifted)
        lifted = lift_affine_transition(matrix, shifted, dim, degree)
        vstate = matvec_row(vstate, lifted)
        assert vstate == lift_initial(state, dim, degree)
        assert eval_poly(poly, state) == sum(v * c for v, c in zip(vstate, read))


def test_affine_lift_equals_augmented_linear_lift():
    rng = random.Random(11)
    degree = 2
    for dim in (1, 2):
        for _ in range(4):
            matrix = rand_matrix(rng, dim)
            offset = [rand_fraction(rng) for _ in range(dim)]
            augmented = [row + [F(0)] for row in matrix]
            augmented.append(list(offset) + [F(1)])
            big = lift_transition(augmented, dim + 1, degree)
            small = lift_affine_transition(matrix, offset, dim, degree)
            basis_big = monomial_basis(dim + 1, degree)
            basis_small = monomial_basis(dim, degree)
            keep = [i for i, m in enumerate(basis_big) if m[-1] == 0]
            assert [basis_big[i][:-1] for i in keep] == basis_small
            for r, mono in enumerate(basis_small):
                group = [i for i, m in enumerate(basis_big) if m[:-1] == mono]
                for c, j in enumerate(keep):
                    assert sum(big[i][j] for i in group) == small[r][c]


def test_polynomial_lift_escape_returns_none():
    escape = [{(1, 1): F(1)}, {(0, 1): F(1)}]
    assert lift_polynomial_transition(escape, 2, 1) is None
    square = [{(2,): F(1)}]
    assert lift_polynomial_transition(square, 1, 1) is None
    assert lift_polynomial_transition(square, 1, 2) is None
    cubic = [{(3,): F(1)}]
    assert lift_polynomial_transition(cubic, 1, 2) is None


def test_polynomial_lift_closed_families_match_simulation():
    dim, degree = 2, 2
    cases = [
        ([{(0, 1): F(1)}, {(1, 0): F(1)}], [[F(0), F(1)], [F(1), F(0)]]),
        ([{(1, 0): F(2)}, {(0, 1): F(1, 3)}], [[F(2), F(0)], [F(0), F(1, 3)]]),
        ([{(1, 0): F(1), (0, 1): F(1)}, {(0, 1): F(1)}], [[F(1), F(0)], [F(1), F(1)]]),
    ]
    rng = random.Random(23)
    poly = {(2, 0): F(1), (1, 1): F(-1), (0, 2): F(1, 2), (0, 0): F(2, 3)}
    read = lift_readout(poly, dim, degree)
    for transitions, matrix in cases:
        lifted = lift_polynomial_transition(transitions, dim, degree)
        assert lifted is not None
        assert lifted == lift_transition(matrix, dim, degree)
        initial = [rand_fraction(rng) for _ in range(dim)]
        state = list(initial)
        vstate = lift_initial(initial, dim, degree)
        for _ in range(6):
            assert eval_poly(poly, state) == sum(v * c for v, c in zip(vstate, read))
            state = matvec_row(state, matrix)
            vstate = matvec_row(vstate, lifted)
            assert vstate == lift_initial(state, dim, degree)


def test_polynomial_lift_agrees_with_linear_lift_on_random_matrices():
    rng = random.Random(5)
    for dim in (1, 2, 3):
        for _ in range(4):
            matrix = rand_matrix(rng, dim)
            transitions = []
            for var in range(dim):
                poly = {}
                for k in range(dim):
                    if matrix[k][var]:
                        mono = tuple(1 if j == k else 0 for j in range(dim))
                        poly[mono] = matrix[k][var]
                transitions.append(poly)
            assert lift_polynomial_transition(transitions, dim, 2) == lift_transition(matrix, dim, 2)


def test_affine_conjugate_pair_decided_equivalent():
    rng = random.Random(3)
    dim, degree = 2, 2
    matrix = rand_matrix(rng, dim)
    offset = [rand_fraction(rng) for _ in range(dim)]
    initial = [rand_fraction(rng) for _ in range(dim)]
    poly = {(2, 0): F(1), (1, 1): F(1, 2), (0, 1): F(-2), (0, 0): F(1, 3)}
    transform = [[F(1), F(1, 2)], [F(0), F(1)]]
    inverse = inverse2(transform)
    matrix_b = matmul(matmul(inverse, matrix), transform)
    offset_b = matvec_row(offset, transform)
    initial_b = matvec_row(initial, transform)
    poly_b = compose_poly_linear(poly, inverse)
    state_a, state_b = list(initial), list(initial_b)
    for _ in range(6):
        assert eval_poly(poly, state_a) == eval_poly(poly_b, state_b)
        state_a = affine_step(state_a, matrix, offset)
        state_b = affine_step(state_b, matrix_b, offset_b)
    result = compare(
        LinearRepresentation(build_affine_spec(matrix, offset, initial, poly, degree)),
        LinearRepresentation(build_affine_spec(matrix_b, offset_b, initial_b, poly_b, degree)),
    )
    assert result["status"] == "equivalent", result.get("witness")


def test_affine_inequivalent_pair_witness_replays_exactly():
    degree = 2
    matrix = [[F(1, 2), F(0)], [F(0), F(1, 3)]]
    offset = [F(1), F(-1)]
    initial = [F(2), F(1)]
    poly_a = {(2, 0): F(1), (0, 0): F(1)}
    poly_b = {(2, 0): F(1), (0, 1): F(1), (0, 0): F(1)}
    result = compare(
        LinearRepresentation(build_affine_spec(matrix, offset, initial, poly_a, degree)),
        LinearRepresentation(build_affine_spec(matrix, offset, initial, poly_b, degree)),
    )
    assert result["status"] == "different"
    witness = result["witness"]
    word = witness["word"]
    state_a, state_b = list(initial), list(initial)
    outs_a = [eval_poly(poly_a, state_a)]
    outs_b = [eval_poly(poly_b, state_b)]
    for _ in word:
        state_a = affine_step(state_a, matrix, offset)
        state_b = affine_step(state_b, matrix, offset)
        outs_a.append(eval_poly(poly_a, state_a))
        outs_b.append(eval_poly(poly_b, state_b))
    position = len(word)
    assert outs_a[position] != outs_b[position]
    assert witness["left"]["y"] == wire_value(outs_a[position])
    assert witness["right"]["y"] == wire_value(outs_b[position])
    assert all(outs_a[i] == outs_b[i] for i in range(position))


def test_worker_op_affine_and_closure_escape():
    from python.worker_op_decidability_island import op_decidability_island

    left = {"dim": 1, "degree": 2, "matrix": [["1/2"]], "offset": ["1"], "initial": ["2"],
            "readout": [{"powers": [2], "value": "1"}]}
    right = {"dim": 2, "degree": 2, "matrix": [["1/2", "0"], ["0", "1/3"]], "offset": ["1", "0"],
             "initial": ["2", "5"], "readout": [{"powers": [2, 0], "value": "1"}]}
    done = op_decidability_island(None, {"action": "affine_lift_equivalence", "left": left, "right": right})[0]["done"]
    assert done["output"]["schema"] == "application/json"
    assert done["output"]["value"]["status"] == "equivalent"
    escape = {"dim": 1, "degree": 1, "transitions": [[{"powers": [2], "value": "1"}]], "initial": ["1"],
              "readout": [{"powers": [1], "value": "1"}]}
    done = op_decidability_island(None, {"action": "polynomial_lift_equivalence", "left": escape, "right": escape})[0]["done"]
    value = done["output"]["value"]
    assert value["status"] == "undetermined"
    assert value["reason"] == "monomial-closure-escaped"