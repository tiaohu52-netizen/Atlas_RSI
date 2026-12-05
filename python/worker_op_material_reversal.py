"""Attribute conditional policy reversals and challenge the transport of their measured state effects."""

operation_description = "归因条件策略反转：按 operation 走离线画像、分解、迁移预测与打分，或在真实模型上跑角色确认与路径测量。"
operation_when_not = "profile、decompose、forecast、score、study 是离线计算，没有真实模型的因果证据；role_confirmation 与 routes 要加载模型，驻留会话激活时直接报错。"

operation_required = ["operation"]
operation_goals = [
   "归因条件策略反转并挑战其状态效应的可迁移性", "材料反转分解与预测", "attribute conditional policy reversals and challenge transport",
   "profile decompose and forecast material reversals", "条件策略反转归因"]
operation_port_gap = "The operation selects offline profiling, decomposition, transport forecasting, or physical model trials."


def op_material_reversal(worker, req):
    from atlas_runtime.material_reversal import decompose, forecast, profile, score_forecast
    op=req["operation"]
    if op=="role_confirmation":
        from atlas_runtime.readout_role_confirmation import confirm
        from atlas_runtime.parameter_edit import ParameterEditRestoreError
        if getattr(worker,"_live_generation",None) is not None: raise ValueError("a resident generation session is active")
        before=dict(worker.load_counts)
        loaded=worker.load(req["model"])
        try: result=confirm(loaded,req,worker.device)
        except ParameterEditRestoreError:
            worker.unload(req["model"])
            raise
        result["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
        count=result["discovery_forwards"]+sum(result[arm]["resources"][key] for arm in ("tied","readout_only")
                    for key in ("backbone_forwards","native_control_forwards","discovery_forwards"))
        return [{"done":{"output":{"schema":"application/json","value":result},"n_forward":count,"device":worker.device}}]
    if op=="routes":
        from atlas_runtime.material_reversal_routes import routes
        from atlas_runtime.parameter_edit import ParameterEditRestoreError
        if getattr(worker,"_live_generation",None) is not None: raise ValueError("a resident generation session is active")
        before=dict(worker.load_counts)
        loaded=worker.load(req["model"])
        try: result=routes(loaded,req,worker.device)
        except ParameterEditRestoreError:
            worker.unload(req["model"])
            raise
        ledger=result["resources"]
        ledger["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
        return [{"done":{"output":{"schema":"application/json","value":result},
                         "n_forward":ledger["backbone_forwards"]+ledger["discovery_forwards"],"device":worker.device}}]
    if op=="profile": value=profile(req,outcomes=True)
    elif op=="decompose": value=decompose(req)
    elif op=="forecast": value=forecast(req)
    elif op=="score": value=score_forecast(req)
    elif op=="study":
        panels={k:profile(r,outcomes=True) for k,r in req["panels"].items()}
        comparisons={}
        for label,pair in req["comparisons"].items():
            comparisons[label]=decompose(dict(profiles=[panels[k] for k in pair["panels"]],
                bootstrap=req["bootstrap"],minimum_documents=req["minimum_documents"],
                paired_documents=pair["paired_documents"]))
        value=dict(profiles=panels,comparisons=comparisons)
    else: raise ValueError("expected profile, decompose, forecast, score, study or routes")
    return [{"done":{"output":{"schema":"application/json","value":value},"n_forward":0,"device":"cpu"}}]
