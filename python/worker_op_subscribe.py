operation_description = "从事件流文件的游标处往后读新记录，回出事件、下一游标与还剩多少字节。"
operation_when_not = "它按字节偏移读 NDJSON 事件流，别的格式不认；给了 cursor_path 就真的会改写那个游标文件；timeout 默认 0，读不到东西立刻返回而不是等，limit 是单次最多回多少条。"

operation_effect = "read"
operation_required = ["path"]
operation_goals = [
   "按游标读取事件流的新记录", "事件流订阅", "tail an event stream from a stored cursor",
   "subscribe to new event stream records", "事件流游标订阅"]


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