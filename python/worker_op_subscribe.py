operation_effect = "read"
operation_required = ["path"]


def op_subscribe(worker, req):
    from atlas_runtime.event_stream import read_cursor, tail, write_cursor
    cursor = req.get("cursor")
    cursor_path = req.get("cursor_path")
    if cursor is None and cursor_path:
        cursor = read_cursor(cursor_path)
    result = tail(
        req["path"],
        cursor=int(cursor or 0),
        limit=int(req.get("limit", 100)),
        timeout=float(req.get("timeout", 0.0)),
    )
    if cursor_path:
        write_cursor(cursor_path, result["next_cursor"])
    return [{"done": {"output": {"schema": "application/json", "value": result},
                      "n_forward": 0, "device": "cpu"}}]