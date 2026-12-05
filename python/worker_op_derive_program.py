"""Compile a demand query using the installed native operation catalog and Worker declarations."""
import json
import subprocess

from atlas_runtime.derivation_program import PLAN_SCHEMA

operation_description = "用已安装的原生操作目录与 worker 声明，把一个需求查询编译成可执行的派生计划。"
operation_when_not = "它要本机装好的原生 catalog 可执行面，缺了就编译不了；它只出计划，不执行步骤，也不替调用方取派生值。"

operation_effect = "read"
operation_required = ["research"]
operation_ports = {"inputs": {}, "output": PLAN_SCHEMA}
operation_goals = [
   "用已安装的原生操作目录与 worker 声明编译派生计划", "按目标编译派生程序",
   "compile a derivation program against the native operation catalog",
   "plan a demand query over available worker operations", "派生程序编译"]


def op_derive_program(worker, req):
    from worker_protocol import operation_index,mode_index
    from atlas_runtime.paths import native_executable
    from atlas_runtime.derivation_program import catalog_operations,compile_program
    catalog = req.get("native_catalog")
    eligible = req.get("planner_eligible")
    executable=None
    def _executable():
        nonlocal executable
        if executable is None:
            executable = native_executable()
        return executable
    def read(*args):
        proc=subprocess.run([_executable(),*args,"--json"],cwd=req.get("catalog_workspace"),
                            capture_output=True,check=False)
        if proc.returncode:
            raise ValueError(proc.stderr.decode("utf8",errors="replace")[-1400:])
        return json.loads(proc.stdout)
    if catalog is None:
        catalog=read("component","catalog")
    if eligible is None:
        coverage=read("agent","coverage")
        eligible = coverage["planner"]["eligible"]
    workers=operation_index(discovery=True)
    operations=catalog_operations(catalog["operations"],set(eligible),[*workers,*mode_index(workers)])
    research=req["research"]
    if "targets" not in research.get("derive",{}):
        from atlas_runtime.goal_schedule import compile_goal
        from atlas_runtime.research_archive import work_root
        from atlas_runtime.paths import project_root
        def sessions():
            if not req.get("current_host"):
                return req.get("host_sessions",[])
            proc=subprocess.run([_executable(),"agent","live","-","--root",req["task_root"],"--json"],
                                input=b'{"action":"list"}',capture_output=True,timeout=10)
            if proc.returncode:
                raise ValueError(proc.stderr.decode("utf8",errors="replace")[-1000:])
            return json.loads(proc.stdout)["sessions"]
        result=compile_goal(research,operations,work_root(req.get("archive_root")),
                            req.get("catalog_workspace") or project_root(),req.get("task_root"),sessions)
        return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
    if req.get("archive_root") and research["derive"].get("archives"):
        from pathlib import Path
        archives=[]
        for query in research["derive"]["archives"]:
            work=Path(req["catalog_workspace"])/query["work"] if "work" in query else req["archive_root"]
            archive=dict(query,work=str(work))
            if query.get("store"):
                archive["store"]=str(Path(req["catalog_workspace"])/query["store"])
            archives.append(archive)
        research=dict(research,derive=dict(research["derive"],archives=archives))
    result=compile_program(research,operations)
    return [{"done":{"output":{"schema":result["schema"],"value":result},"n_forward":0,"device":"cpu"}}]
