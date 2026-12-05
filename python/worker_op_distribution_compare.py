operation_description = "比较多次重复抽样得到的两个分布，给出显著性判据与容差。"
operation_when_not = "它只吃已经抽好的重复样本，不自己抽样：没有 repetitions 就什么也判不了。"

operation_effect = "read"
operation_required = ["repetitions"]
operation_goals = [
   "比较多次重复抽样得到的分布", "分布一致性检验", "compare distributions from repeated samples",
   "distribution comparison with alpha and tolerance", "重复抽样分布比较"]


def op_distribution_compare(worker, req):
    from atlas_runtime.specimens.distribution_compare import compare_distributions
    report = compare_distributions(
        req["repetitions"],
        alpha=float(req.get("alpha", 0.01)),
        tolerance=float(req.get("tolerance", 1e-9)),
    )
    return [{"done": {"output": {"schema": "application/json", "value": report},
                      "n_forward": 0, "device": "cpu"}}]