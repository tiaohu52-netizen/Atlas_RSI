"""Paired all-token teacher-forced NLL of an explicitly frozen weight direction."""

operation_description = "在冻结的权重方向上做整篇文档的成对 teacher-forced NLL，并把结果绑定到父态与编辑摘要。"
operation_when_not = "它要冻结方向与成对摘要校验（expected_base_digest、expected_candidate_sha256），对不上就没有可比性；驻留生成会话开着时不能用。"

operation_effect = "read"
operation_required = ["model", "panel", "axes", "candidate_point", "expected_base_digest",
                      "expected_candidate_sha256", "control_sequences", "control_max_abs_nll_error",
                      "sequence_block", "vocab_block", "segments", "tile_elements", "interval"]
operation_goals = [
   "成对比较冻结权重方向的全 token teacher-forced NLL", "整文档似然对比",
   "paired all token teacher forced NLL under a frozen weight direction",
   "full document likelihood bound to parent and edit digests", "整篇文档的成对似然"]
operation_port_gap = "The report binds per-document losses to exact parent and edit digests. Its panel and control settings are plain JSON."


def op_full_document_likelihood(worker, req, emit_observation=None):
    from atlas_runtime.full_document_likelihood import compare
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    if getattr(worker,"_live_generation",None) is not None:
        raise ValueError("use a separate worker or close the live session before full-document scoring")
    spec=req["model"]
    prior_counts=worker.load_counts.copy()
    loaded=worker.load(spec)
    def observed(document,count,targets):
        emit_observation({"observe":dict(node="full_document_likelihood",status="ok",unit="document",
                                         value=count,meta=dict(document=document,targets=targets))})
    try:
        result=compare(loaded,req,on_document=observed if emit_observation else None)
    except ParameterEditRestoreError:
        worker.unload(spec)
        raise
    res=result["resources"]
    res["model_load_counts"]={k:v-prior_counts[k] for k,v in worker.load_counts.items()}
    return [{"done":dict(output={"schema":"application/json","value":result},device=worker.device,
                         n_forward=res["discovery_forwards"]+res["backbone_forwards"]+res["dense_control_forwards"])}]
