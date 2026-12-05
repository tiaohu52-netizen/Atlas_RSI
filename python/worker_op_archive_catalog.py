"""Browse a local research collection without executing its model or methods."""
from atlas_runtime.research_archive import CATALOG_SCHEMA, catalog

operation_description = "浏览本地研究集合，不执行模型或方法。"
operation_when_not = "要取具体结果内容时用 archive_read。"

operation_effect="read"
operation_required=["collection"]
operation_ports={"inputs":{},"output":CATALOG_SCHEMA}
operation_goals = [
   "浏览本地研究归档目录而不执行其中模型与方法", "研究归档目录清单", "browse a local research archive catalog",
   "list archived research results without running them", "研究归档目录"]


def op_archive_catalog(worker,req):
    value=catalog(req)
    return [{"done":{"output":{"schema":CATALOG_SCHEMA,"value":value},"n_forward":0,"device":"cpu"}}]
