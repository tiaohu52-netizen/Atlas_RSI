use super::*;

fn problem(budget: u64, items: &[(&str, u64, f64)]) -> BudgetProblem {
    BudgetProblem::new(
        "toy",
        budget,
        items
            .iter()
            .map(|(id, cost, benefit)| BudgetItem::new(*id, *cost, *benefit))
            .collect(),
    )
}

fn brute_force(items: &[(u64, f64)], budget: u64) -> f64 {
    fn rec(items: &[(u64, f64)], index: usize, remaining: u64) -> f64 {
        if index == items.len() {
            return 0.0;
        }
        let skip = rec(items, index + 1, remaining);
        let (cost, benefit) = items[index];
        if cost <= remaining {
            benefit.max(skip).max(benefit + rec(items, index + 1, remaining - cost))
        } else {
            skip
        }
    }
    rec(items, 0, budget)
}

#[test]
fn exact_dp_matches_brute_force() {
    let items = [
        ("a", 3, 5.0),
        ("b", 4, 6.0),
        ("c", 5, 7.0),
        ("d", 2, 2.0),
    ];
    let solved = solve(&problem(7, &items)).unwrap();
    assert_eq!(solved.method, SolveMethod::DpExact);
    assert_eq!(solved.status, SolveStatus::Optimal);
    assert_eq!(solved.scaled_unit_bytes, Some(1));
    assert!((solved.total_benefit - 11.0).abs() < 1e-12);
    let ids: Vec<&str> = solved.selected.iter().map(|item| item.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"]);

    let raw: Vec<(u64, f64)> = items.iter().map(|(_, cost, benefit)| (*cost, *benefit)).collect();
    assert!((solved.total_benefit - brute_force(&raw, 7)).abs() < 1e-12);
    assert!(solved.bound.gap.unwrap().abs() < 1e-12);
}

#[test]
fn dp_respects_gcd_scaling() {
    let items = [
        ("a", 40, 10.0),
        ("b", 60, 12.0),
        ("c", 80, 14.0),
    ];
    let solved = solve(&problem(100, &items)).unwrap();
    assert_eq!(solved.method, SolveMethod::DpExact);
    assert_eq!(solved.scaled_unit_bytes, Some(20));
    assert_eq!(solved.scaled_capacity, Some(5));
    assert!((solved.total_benefit - 22.0).abs() < 1e-12);
    let ids: Vec<&str> = solved.selected.iter().map(|item| item.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"]);
}

#[test]
fn negative_benefit_is_excluded_not_accumulated() {
    let solved = solve(&problem(10, &[("bad", 2, -3.0), ("zero", 1, 0.0)])).unwrap();
    assert_eq!(solved.status, SolveStatus::Empty);
    assert!(solved.selected.is_empty());
    assert_eq!(solved.total_benefit, 0.0);
    assert!(solved
        .excluded
        .iter()
        .all(|item| item.reason == ExcludeReason::NonPositiveBenefit));
}

#[test]
fn zero_cost_items_are_always_selected() {
    let solved = solve(&problem(4, &[("free", 0, 1.0), ("paid", 5, 3.0)])).unwrap();
    assert_eq!(solved.status, SolveStatus::Optimal);
    assert_eq!(solved.method, SolveMethod::Trivial);
    assert_eq!(solved.selected.len(), 1);
    assert_eq!(solved.selected[0].id, "free");
    assert_eq!(solved.selected[0].ratio, None);
    assert!(solved
        .excluded
        .iter()
        .any(|item| item.id == "paid" && item.reason == ExcludeReason::OverBudget));
    assert!((solved.bound.lp_upper - 1.0).abs() < 1e-12);
}

#[test]
fn zero_budget_yields_empty_solution() {
    let solved = solve(&problem(0, &[("a", 1, 5.0)])).unwrap();
    assert_eq!(solved.status, SolveStatus::Empty);
    assert_eq!(solved.total_cost_bytes, 0);
    assert_eq!(solved.bound.gap_ratio, None);
    assert!(solved
        .excluded
        .iter()
        .any(|item| item.reason == ExcludeReason::OverBudget));
}

#[test]
fn heuristic_path_stays_within_bounds_and_feasible() {
    let items = [
        ("a", 37, 11.0),
        ("b", 51, 17.0),
        ("c", 73, 23.0),
        ("d", 89, 31.0),
        ("e", 101, 34.0),
        ("f", 131, 44.0),
        ("g", 149, 47.0),
        ("h", 181, 58.0),
    ];
    let solved = solve(&problem(400, &items).with_max_exact_states(100)).unwrap();
    assert_eq!(solved.method, SolveMethod::GreedyPlusLp);
    assert_eq!(solved.status, SolveStatus::Heuristic);
    assert!(solved.scaled_unit_bytes.is_none());
    assert!(solved.total_cost_bytes <= 400);
    assert!(solved.bound.lower <= solved.bound.lp_upper);
    assert!(solved.bound.gap.unwrap() >= 0.0);
    let raw: Vec<(u64, f64)> = items.iter().map(|(_, cost, benefit)| (*cost, *benefit)).collect();
    assert!(solved.bound.lp_upper + 1e-9 >= brute_force(&raw, 400));
}

#[test]
fn deterministic_output_for_identical_input() {
    let p = problem(100, &[("a", 10, 2.0), ("b", 10, 2.0), ("c", 21, 4.0)]);
    let first = solve(&p).unwrap();
    let second = solve(&p).unwrap();
    assert_eq!(first, second);
    let ids: Vec<&str> = first.selected.iter().map(|item| item.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b", "c"]);
}

#[test]
fn duplicate_ids_and_non_finite_benefits_are_rejected() {
    let duplicate = problem(10, &[("a", 1, 2.0), ("a", 2, 3.0)]);
    assert!(matches!(solve(&duplicate), Err(BudgetError::DuplicateId(_))));

    let nan = problem(10, &[("a", 1, f64::NAN)]);
    assert!(matches!(solve(&nan), Err(BudgetError::NonFiniteBenefit { .. })));
}

#[test]
fn zero_state_limit_and_wrong_schema_are_rejected() {
    assert!(matches!(
        solve(&problem(10, &[("a", 1, 1.0)]).with_max_exact_states(0)),
        Err(BudgetError::InvalidMaxStates(0))
    ));
    let mut p = problem(10, &[("a", 1, 1.0)]);
    p.schema = "atlas.budget_problem/2".to_string();
    assert!(matches!(solve(&p), Err(BudgetError::UnknownSchema { .. })));
}

#[test]
fn unselected_candidates_are_reported_with_reason() {
    let solved = solve(&problem(5, &[("a", 3, 6.0), ("b", 4, 4.0)])).unwrap();
    assert_eq!(solved.selected.len(), 1);
    assert_eq!(solved.selected[0].id, "a");
    assert!(solved
        .excluded
        .iter()
        .any(|item| item.id == "b" && item.reason == ExcludeReason::NotSelected));
    assert!((solved.bound.lp_upper - 8.0).abs() < 1e-12);
    assert!((solved.bound.gap.unwrap() - 2.0).abs() < 1e-12);
}
