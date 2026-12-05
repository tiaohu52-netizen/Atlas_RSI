"""Read pre-target features on text anchors, or freeze a target-to-source scale map."""
from atlas_runtime.state_study_contracts import FEATURE_CALIBRATION, FEATURE_OBSERVATION
from worker_contracts import typed_output

operation_description = "读目标前的控制器特征并冻结源到目标的刻度映射：calibrate 只在两份已测特征之间拟合分位刻度对应，observe 则要装载模型、施加声明的候选改写去测锚点特征。"
operation_when_not = "calibrate 要求两份观测用同一批锚点文本与同一组特征名，knots 必须落在拟合锚点数之内，否则直接报错；observe 要求没有活跃的常驻生成会话，且改写候选的物理回执要对得上。"

operation_effect = "pure"
operation_ports = {"inputs": {"source": {"schema": FEATURE_OBSERVATION, "required": True},
                             "target": {"schema": FEATURE_OBSERVATION, "required": True}},
                   "output": FEATURE_CALIBRATION}
operation_goals = [
   "在文本锚点上读目标前特征并冻结源到目标的刻度映射", "状态特征锚点校准",
   "read pre target features on text anchors and calibrate a scale map",
   "state feature observation and calibration", "状态特征锚点与刻度校准"]
operation_request = {"phase": "calibrate", "output_contract": FEATURE_CALIBRATION}
operation_required = ["knots"]
operation_port_gap = "The catalogue exposes calibration. Explicit observe reads a checkpoint and returns a different artifact."


def op_state_feature_anchors(worker,req):
    from atlas_runtime.state_feature_transport import observe,calibrate
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if req["phase"]=="calibrate":
        schema=FEATURE_CALIBRATION
        typed_output(req,None,schema)
        value=calibrate(req["source"],req["target"],req["knots"])
        forwards=0
    elif req["phase"]=="observe":
        schema=FEATURE_OBSERVATION
        typed_output(req,None,schema)
        if getattr(worker,"_live_generation",None) is not None:
            raise ValueError("close the active live session before a separate anchor study")
        model=req["model"]
        before=worker.load_counts.copy()
        loaded=worker.load(model)
        calls=0
        def count(*args):
            nonlocal calls
            calls+=1
        hook=loaded.model.register_forward_pre_hook(count)
        try:value=observe(loaded,req,worker.device)
        except ParameterEditRestoreError:
            worker.unload(model)
            raise
        finally:hook.remove()
        value["root_calls"]=calls
        value["load_counts"]={k:v-before[k] for k,v in worker.load_counts.items()}
        forwards=calls+value["backbone_calls"]
    else:raise ValueError("expected observe or calibrate")
    if "output_contract" in req:
        value["schema"]=schema
    return [{"done":{"output":typed_output(req,value,schema),"device":worker.device,"n_forward":forwards}}]
