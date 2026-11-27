"""Compare two measured predictors across documents, keeping the paired material means."""
from atlas_runtime.loss_panel import CONTRAST_SCHEMA, PANEL_SCHEMA, compare

operation_ports = {"inputs":{"panel":{"schema":PANEL_SCHEMA,"required":True}}, "output":CONTRAST_SCHEMA}
operation_effect = "pure"
operation_required = ["panel","parent","alternative"]


def op_material_loss_contrast(worker, request):
    result = compare(request["panel"], request["parent"], request["alternative"])
    return [{"done":{"output":{"schema":CONTRAST_SCHEMA,"value":result},"n_forward":0,"device":"cpu"}}]
