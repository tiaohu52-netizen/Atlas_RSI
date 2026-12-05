
"""Worker 路径事实：worker 目录、运行时根目录与唯一的进程入口。

这里只**读**位置；sys.path 的装配由 :func:`install_runtime_paths` 负责，
入口与各 op 模块共用这一份口径。
"""
import os
import sys

# ---------------------------------------------------------------------------
# 找 atlas_runtime 与 worker 的 op 模块
# ---------------------------------------------------------------------------
# worker 位于工作区的 python/ 下；运行时目录与 python/ 同级。
# 目录不同时可用 ATLAS_RUNTIME_ROOT 指定运行时所在的父目录。

#: worker 目录：入口、op 模块、探针族登记表与本文件同目录。
_HERE = os.path.dirname(os.path.abspath(__file__))
#: 运行时根目录（atlas_runtime 的父目录）。
_PARENT = os.path.dirname(_HERE)
#: 运行时根目录：默认是工作区根，可用 ATLAS_RUNTIME_ROOT 覆盖。
_RUNTIME_ROOT = os.environ.get("ATLAS_RUNTIME_ROOT") or _PARENT
#: 唯一的 Python 进程入口（CLI 按路径起它；provenance.script 必须指向它）。
_ENTRY = os.path.join(_HERE, "atlas_worker.py")


def install_runtime_paths() -> None:
    """把运行时根与 worker 目录放进 sys.path（拆分前入口的同一段口径）。

    运行时根先装、worker 目录在前 -- 与拆分前逐字一致。
    """
    if _RUNTIME_ROOT and os.path.isdir(os.path.join(_RUNTIME_ROOT, "atlas_runtime")):
        if _RUNTIME_ROOT not in sys.path:
            sys.path.insert(0, _RUNTIME_ROOT)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
