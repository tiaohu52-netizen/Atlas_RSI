"""atlas_runtime.criteria -- 判据层（纯函数）"""
from .core import EvalCtx, judge, judge_all, report, to_json   # noqa: F401
from .builtins import all_criteria, load_builtins, REGISTRY      # noqa: F401
