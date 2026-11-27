"""Attribute conditional policy reversals and challenge the transport of their measured state effects."""

operation_required = ["operation"]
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
