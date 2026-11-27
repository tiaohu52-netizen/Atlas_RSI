"""Browse a local research collection without executing its model or methods."""
from atlas_runtime.research_archive import CATALOG_SCHEMA, catalog

operation_effect="read"
operation_required=["collection"]
operation_ports={"inputs":{},"output":CATALOG_SCHEMA}


def op_archive_catalog(worker,req):
    value=catalog(req)
    return [{"done":{"output":{"schema":CATALOG_SCHEMA,"value":value},"n_forward":0,"device":"cpu"}}]
