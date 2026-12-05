"""Current process RSS and process-lifetime high-water RSS, in bytes."""
import sys


def process_memory():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("other_memory_counters", ctypes.c_size_t * 6)]

        counts = Counters()
        counts.cb = ctypes.sizeof(counts)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counts), counts.cb):
            return {"rss_bytes": counts.working_set, "process_peak_rss_bytes": counts.peak_working_set}
        return {}
    import resource
    result = {"process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                          (1 if sys.platform == "darwin" else 1024)}
    try:
        if sys.platform.startswith("linux"):
            import os
            with open("/proc/self/statm", encoding="ascii") as f:
                result["rss_bytes"] = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            import psutil
            result["rss_bytes"] = psutil.Process().memory_info().rss
    except (ImportError, IndexError, OSError, ValueError):
        pass
    return result
