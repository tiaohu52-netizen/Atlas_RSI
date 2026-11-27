"""Bundle a host-compatible CPython interpreter and its selected import environment."""
from __future__ import annotations

from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess


def copy_file(source: Path, destination: Path, link: bool = False) -> None:
    if link:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def interpreter(prefix: Path) -> Path:
    if os.name == "nt":
        names = ("Scripts/python.exe", "python.exe") if (prefix / "pyvenv.cfg").is_file() else ("python.exe",)
    else:
        names = ("bin/python", "bin/python3")
    for name in names:
        path = prefix / name
        if path.is_file():
            return path
    raise ValueError(f"No host-compatible Python interpreter in {prefix}")


def run_python(executable: Path, source: str, cwd: Path) -> dict:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("PYTHON", "ATLAS_"))}
    env.update(PATH="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    result = subprocess.run([str(executable), "-I", "-B", "-X", "utf8", "-c", source],
                            cwd=cwd, env=env, text=True, encoding="utf-8", capture_output=True)
    if result.returncode:
        raise ValueError(f"Python runtime probe failed ({executable}): {result.stderr.strip()}")
    return json.loads(result.stdout)


LAYOUT = """
import json, sys, sysconfig
from pathlib import Path
base = {"base": sys.base_prefix, "platbase": sys.base_exec_prefix}
site_dirs = [p for p in sys.path if Path(p).name in ("site-packages", "dist-packages")]
print(json.dumps({
  "version": sys.version.split()[0], "implementation": sys.implementation.name,
  "prefix": sys.prefix, "base": sys.base_prefix, "base_executable": sys._base_executable,
  "stdlib": sysconfig.get_path("stdlib", vars=base), "platstdlib": sysconfig.get_path("platstdlib", vars=base),
  "site_dirs": site_dirs, "import_paths": [p for p in sys.path if p],
  "default_site": sysconfig.get_path("purelib", vars=base),
  "libdir": sysconfig.get_config_var("LIBDIR"), "shared": sysconfig.get_config_var("LDLIBRARY"),
  "soname": sysconfig.get_config_var("INSTSONAME"),
}))
"""


def copy_tree(source: Path, target: Path, link: bool, *, exclude_sites=False) -> None:
    if target.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Package output would recursively copy its own files from {source}")
    excluded = ["__pycache__", "*.pyc", "*.pyo", ".pytest_cache", ".mypy_cache"]
    if exclude_sites:
        excluded.extend(("site-packages", "dist-packages"))
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*excluded),
                    dirs_exist_ok=True, copy_function=lambda a, b: copy_file(Path(a), Path(b), link))


def copy_base(layout: dict, target: Path, link: bool) -> None:
    base = Path(layout["base"])
    target.mkdir(parents=True)
    if os.name == "nt":
        for item in base.iterdir():
            if item.is_file():
                copy_file(item, target / item.name, link)
            elif item.name in {"DLLs", "Lib", "tcl"}:
                copy_tree(item, target / item.name, link, exclude_sites=True)
        return

    # A distro CPython can have /usr as its base prefix. Copy the interpreter
    # and Python's own stdlib and shared library, not the whole host installation.
    binary = Path(layout["base_executable"]).resolve(strict=True)
    (target / "bin").mkdir()
    copy_file(binary, target / "bin/python", link)
    for alias in {"python3", binary.name} - {"python"}:
        (target / "bin" / alias).symlink_to("python")
    for library in {Path(layout["stdlib"]), Path(layout["platstdlib"])}:
        if library.is_dir():
            copy_tree(library, target / library.relative_to(base), link, exclude_sites=True)
    if layout["libdir"]:
        libdir = Path(layout["libdir"])
        for name in {layout["shared"], layout["soname"]} - {None, ""}:
            source = libdir / name
            if source.is_file():
                destination = target / source.relative_to(base)
                destination.parent.mkdir(parents=True, exist_ok=True)
                copy_file(source.resolve(), destination, link)


def validate_site(source: Path) -> None:
    # A source-only editable install would introduce a dependency on another
    # working tree, even though its .dist-info directory appeared in the manifest.
    for direct in source.glob("*.dist-info/direct_url.json"):
        info = json.loads(direct.read_text(encoding="utf-8"))
        if info.get("dir_info", {}).get("editable"):
            raise ValueError(f"Editable package {direct.parent.name} needs a wheel installation for relocation")
    for file in [*source.glob("*.pth"), *source.glob("*.egg-link")]:
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "import ", "import\t")):
                continue
            location = Path(line)
            if location.is_absolute() or not (source / location).resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Non-relocatable import path in {file}: {line}")


def bounded_import_paths(raw: list[str], roots: tuple[Path, ...]) -> list[Path]:
    paths = []
    for value in raw:
        location = Path(value)
        resolved = location.resolve()
        if not location.is_absolute() or not any(resolved.is_relative_to(root) for root in roots):
            raise ValueError(f"Python import path outside the selected runtime: {value}")
        if resolved not in paths:
            paths.append(resolved)
    return paths


def copy_windows_crt(source: Path, target: Path) -> list[str]:
    """Install the selected redist's CRT family together; CPython may supply older runtimes."""
    source = source.resolve(strict=True)
    required = {"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"}
    companions = {"concrt140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
                  "msvcp140_codecvt_ids.dll", "vcruntime140_threads.dll"}
    files = {name: source / name for name in required | companions if (source / name).is_file()}
    if missing := required - files.keys():
        raise ValueError(f"Incomplete Windows CRT directory {source}: missing {sorted(missing)}")
    for name, file in files.items():
        # Replace the directory entry rather than modifying any native DLL
        # sharing a hard link with the build interpreter during local testing.
        temporary = target / (name + ".atlas-tmp")
        shutil.copy2(file, temporary)
        temporary.replace(target / name)
    return sorted(files)


def check_windows_crt(target: Path, files: list[str]) -> dict:
    result = run_python(interpreter(target), WINDOWS_CRT_PROBE, target)
    local = all(origin == "app_local" for origin in result.values())
    if files and not local:
        raise ValueError(f"Bundled Torch loaded Windows CRT modules outside its Python directory: {result}")
    return {"deployment": "app_local" if local else "host_vc_redistributable_required",
            "files": files, "probed_modules": result}


def bundle_python(prefix: Path, target: Path, with_sites: bool, model_ready: bool, link: bool,
                  windows_crt: Path | None = None) -> dict:
    prefix = prefix.resolve(strict=True)
    layout = run_python(interpreter(prefix), LAYOUT, prefix)
    if layout["implementation"] != "cpython":
        raise ValueError(f"Unsupported runtime implementation {layout['implementation']}")
    source_paths = (
        bounded_import_paths(layout["import_paths"], (prefix, Path(layout["base"]).resolve()))
        if with_sites else []
    )
    copy_base(layout, target, link)
    crt_files = copy_windows_crt(windows_crt, target) if windows_crt else []
    site = target / Path(layout["default_site"]).relative_to(layout["base"])
    packaged_sites = []
    # Preserve precedence when a venv explicitly includes system site packages.
    sources = list(dict.fromkeys(Path(item).resolve() for item in layout["site_dirs"]))
    if with_sites:
        for index, source in enumerate(sources):
            if not source.is_dir():
                continue
            destination = site if index == 0 else site / f"_atlas_site_{index}"
            # A repack can already have active wheel directories below this site
            # (including locations brought in by site.addsitedir from another .pth).
            for active in source_paths:
                if active.is_dir() and active.is_relative_to(source):
                    validate_site(active)
            copy_tree(source, destination, link)
            packaged_sites.append(destination)
        if len(packaged_sites) > 1:
            # addsitedir also processes any legitimate relative .pth entries
            # in the inherited site, just as the original interpreter did.
            for index, installed in enumerate(packaged_sites[1:], 1):
                relative = installed.relative_to(site).as_posix()
                line = f"import os, site, sysconfig; site.addsitedir(os.path.join(sysconfig.get_path('purelib'), {relative!r}))\n"
                (site / f"zz_atlas_inherited_{index}.pth").write_text(line, encoding="utf-8")
    bundled = interpreter(target)
    relocated = run_python(bundled, LAYOUT, target)
    if Path(relocated["prefix"]).resolve() != target.resolve() or Path(relocated["base"]).resolve() != target.resolve():
        raise ValueError("Bundled Python still resolves its prefix to the build host")
    # A previously bundled interpreter can expose inherited wheels via a relative
    # .pth below site-packages. Inventory their real locations in import order.
    active_paths = bounded_import_paths(relocated["import_paths"], (target.resolve(),))
    installed_sites = [path for path in active_paths if path.exists() and
                       any(path.is_relative_to(site_root.resolve()) for site_root in packaged_sites)]
    distributions = {}
    for directory in installed_sites:
        for dist in metadata.distributions(path=[str(directory)]):
            if name := dist.metadata.get("Name"):
                distributions.setdefault(name, dist.version)
    result = {
        "implementation": layout["implementation"], "version": layout["version"],
        "site_paths": [path.relative_to(target).as_posix() for path in installed_sites],
        "distributions": dict(sorted(distributions.items())), "verified": ["interpreter"],
    }
    if model_ready:
        probe = run_python(bundled, MODEL_PROBE, target)
        if not probe["from_bundle"] or probe["value"] != 11:
            raise ValueError(f"Bundled model runtime did not satisfy its CPU probe: {probe}")
        result["verified"].append("torch_cpu")
        result["verified"].extend(probe["optional_checks"])
        result["torch_cpu"] = probe
        if os.name == "nt":
            result["windows_crt"] = check_windows_crt(target, crt_files)
            if result["windows_crt"]["deployment"] == "app_local":
                result["verified"].append("windows_crt_app_local")
    elif windows_crt:
        result["windows_crt"] = {"deployment": "files_included", "files": crt_files}
    return result


WINDOWS_CRT_PROBE = """
import ctypes, json, sys
from pathlib import Path
from ctypes import wintypes
import torch
assert torch.tensor([1.], device="cpu").sum().item() == 1.
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel.GetModuleHandleW.restype = wintypes.HMODULE
kernel.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
kernel.GetModuleFileNameW.restype = wintypes.DWORD
home = Path(sys.executable).resolve().parent
modules = {}
for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    handle = kernel.GetModuleHandleW(name)
    if not handle:
        modules[name] = "not_loaded"
        continue
    path = ctypes.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(handle, path, len(path)):
        raise ctypes.WinError(ctypes.get_last_error())
    modules[name] = "app_local" if Path(path.value).resolve().parent == home else "host"
print(json.dumps(modules))
"""


MODEL_PROBE = """
import importlib.util, json, math, sys
from pathlib import Path
import numpy, safetensors, torch, transformers
from transformers import AutoModelForCausalLM
mods = [numpy, safetensors, torch, transformers]
matrix = torch.tensor([1., 2.], device="cpu")
other = torch.from_numpy(numpy.array([3., 4.], dtype=numpy.float32))
checks = {}
if importlib.util.find_spec("scipy"):
    import scipy
    from scipy.stats import ttest_rel
    statistic = float(ttest_rel([3., 5., 8.], [2., 4., 6.]).statistic)
    if not math.isclose(statistic, 4.0):
        raise RuntimeError(f"Unexpected paired statistic {statistic}")
    mods.append(scipy)
    checks["paired_statistics"] = {"statistic": statistic}
if importlib.util.find_spec("jsonschema"):
    import jsonschema
    check = jsonschema.Draft202012Validator({"type": "number"})
    if not check.is_valid(1) or check.is_valid("not-a-number"):
        raise RuntimeError("Bundled JSON Schema validator failed its positive/negative controls")
    mods.append(jsonschema)
    checks["json_schema_validation"] = {"positive_and_negative": True}
if importlib.util.find_spec("peft"):
    import peft
    config = transformers.LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=24,
                                      num_hidden_layers=1, num_attention_heads=2)
    model = peft.get_peft_model(transformers.LlamaForCausalLM(config), peft.LoraConfig(
        r=2, lora_alpha=4, target_modules=["v_proj"], task_type="CAUSAL_LM")).eval()
    with torch.inference_mode():
        logits = model(torch.tensor([[1, 2]])).logits
    if logits.shape != (1, 2, 16) or not torch.isfinite(logits).all().item():
        raise RuntimeError("Bundled PEFT adapter failed a local CPU forward")
    mods.append(peft)
    checks["peft_forward"] = {"logits_shape": list(logits.shape)}
from importlib import metadata
print(json.dumps({"from_bundle": all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()) for m in mods),
                  "versions": {m.__name__: metadata.version(m.__name__) for m in mods},
                  "optional_checks": checks, "value": float(matrix @ other)}))
"""
