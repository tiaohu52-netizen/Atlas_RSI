"""Process-lifetime resident memory high-water mark, in bytes."""
from atlas_runtime.process_memory import process_memory


def peak_working_set_bytes():
    return process_memory()["process_peak_rss_bytes"]
