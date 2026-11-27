operation_effect = "read"
operation_required = ["repetitions"]


def op_distribution_compare(worker, req):
    from atlas_runtime.specimens.distribution_compare import compare_distributions
    report = compare_distributions(
        req["repetitions"],
        alpha=float(req.get("alpha", 0.01)),
        tolerance=float(req.get("tolerance", 1e-9)),
    )
    return [{"done": {"output": {"schema": "application/json", "value": report},
                      "n_forward": 0, "device": "cpu"}}]