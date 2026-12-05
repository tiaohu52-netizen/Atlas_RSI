"""Compare two measured predictors across documents, keeping the paired material means."""
from atlas_runtime.loss_panel import CONTRAST_SCHEMA, PANEL_SCHEMA, compare

operation_description = "在配对文档上比较两个已测预测器，保留按材料的配对均值，产出可供分组漂移计算的对照。"
operation_when_not = "它只比较同一损失面板上的两个不同预测器，面板里每篇文档只能属于一种材料、损失必须有限非负；它不给显著性裁定。"

operation_ports = {"inputs":{"panel":{"schema":PANEL_SCHEMA,"required":True}}, "output":CONTRAST_SCHEMA}
operation_goals = [
   "按文档比较两个已测预测器并保留配对材料均值", "材料损失对比", "compare two measured predictors with paired material means",
   "material loss contrast across documents", "配对材料均值对比"]
operation_effect = "pure"
operation_required = ["panel","parent","alternative"]


def op_material_loss_contrast(worker, request):
    result = compare(request["panel"], request["parent"], request["alternative"])
    return [{"done":{"output":{"schema":CONTRAST_SCHEMA,"value":result},"n_forward":0,"device":"cpu"}}]
