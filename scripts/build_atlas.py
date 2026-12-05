"""Build the native entry points, publish finished binaries and release this build's scratch space."""
import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def _atomic_publish(sources, destination):
    """Atomically publish built binaries into destination while guarding existing outputs."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    to_copy = [Path(s).resolve() for s in sorted(sources) if Path(s).resolve() != (destination / Path(s).name).resolve()]
    if to_copy:
        # Stage copies on the destination volume before touching an existing executable.
        with tempfile.TemporaryDirectory(prefix=".atlas-publish-", dir=destination) as publishing:
            copies = []
            backups = {}
            for source in to_copy:
                copies.append(Path(shutil.copy2(source, Path(publishing) / source.name)))
                old = destination / source.name
                if old.exists():
                    backup = Path(publishing) / (source.name + ".previous")
                    try:
                        os.link(old, backup)
                    except OSError:
                        shutil.copy2(old, backup)
                    backups[old] = backup
            published = []
            try:
                for file in copies:
                    target = destination / file.name
                    os.replace(file, target)
                    published.append(target)
            except OSError:
                for target in reversed(published):
                    if target in backups:
                        os.replace(backups[target], target)
                    else:
                        target.unlink()
                raise
    return [str(destination / Path(s).name) for s in sorted(sources)]


def restore_protected(protect_dir, destination):
    """Restore cached native binaries from protected storage into destination."""
    protect_dir = Path(protect_dir).resolve()
    if not protect_dir.is_dir():
        return []
    bins = [p for p in protect_dir.iterdir() if p.is_file() and (os.name != "nt" or p.suffix.lower() == ".exe")]
    if not bins:
        return []
    return _atomic_publish(bins, destination)


CORE_TEST_CRATES = (
    "atlas-core",
    "atlas-formula",
    "atlas-compute",
    "atlas-capability",
    "atlas-assembly",
    "atlas-check",
    "atlas-recursion",
    "atlas-desktop",
)


def _test_commands(profile, flags):
    if profile == "full":
        return [["cargo", "test", "--locked", *flags]]
    cmds = [
        ["cargo", "test", "--locked", "-p", crate, "--lib", *flags]
        for crate in CORE_TEST_CRATES
    ]
    # atlas-cli is bin-only: unit tests inside src/ compile into the binary test
    # harnesses, never into the integration test targets below.
    cmds.append(["cargo", "test", "--locked", "-p", "atlas-cli",
                 "--bin", "atlas", "--bin", "atlas-desktop", *flags])
    if profile == "core":
        cmds.extend([
            ["cargo", "test", "--locked", "-p", "atlas-assembly", "--test", "shared_plan", *flags, "--", "--test-threads=1"],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "agent_environment", *flags],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "agent_workflow_hooks", *flags],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "check_rules", *flags],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "cooperation", *flags],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "schema_snapshot", *flags],
            ["cargo", "test", "--locked", "-p", "atlas-cli", "--test", "worker_bridge", *flags],
        ])
    return cmds


def _run_logged(cmd, cwd, env, log_path, *, label, verbose=False,
                echo_prefixes=("test result:",), collect_artifacts=False):
    """静默运行一条命令：控制台只给摘要与失败尾部，全量输出落日志。

    一次冷构建的 cargo 进度行与逐测试行有数万行，直接透传会把真正的错误和
    `test result:` 摘要淹掉；明细写进日志，`--verbose` 恢复实时透传。
    """
    # log_path is optional: without it the build keeps no log file at all.
    log = open(log_path, "a", encoding="utf-8") if log_path is not None else None
    try:
        if log is not None:
            log.write("\n$ %s\n" % " ".join(str(part) for part in cmd))
            log.flush()
        tail = deque(maxlen=200)
        summaries = []
        outputs = set()
        with subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf8",
                              bufsize=1) as proc:
            # 子进程不得继承父进程 stdin：cargo/rustc 的 target-info 探测以 `-`
            # 读 stdin，会把残留控制台输出当 Rust 源码解析。
            proc.stdin.close()
            for line in proc.stdout:
                if log is not None:
                    log.write(line)
                tail.append(line)
                if verbose:
                    sys.stdout.write(line)
                elif any(line.startswith(prefix) for prefix in echo_prefixes):
                    summaries.append(line)
                if collect_artifacts:
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if (msg.get("reason") == "compiler-artifact" and msg.get("executable")
                            and "bin" in msg["target"]["kind"]):
                        outputs.update(Path(f).resolve() for f in msg["filenames"])
            code = proc.wait()
    finally:
        if log is not None:
            log.close()
    return {"code": code, "tail": tail, "summaries": summaries, "outputs": outputs}


def _test_totals(summaries):
    totals = {"passed": 0, "failed": 0, "ignored": 0}
    for line in summaries:
        for key in totals:
            match = re.search(r"(\d+) " + key, line)
            if match:
                totals[key] += int(match.group(1))
    return totals


def _report_failure(log_path, label, tail, keep=40):
    """失败时把最近输出直接给到控制台，并指明完整日志位置。"""
    print("[atlas-build] %s 失败（最近 %d 行）：" % (label, keep), file=sys.stderr)
    for line in list(tail)[-keep:]:
        sys.stderr.write(line)
    if log_path is not None:
        print("[atlas-build] 完整日志：%s" % log_path, file=sys.stderr)


def build(root, destination, scratch, *, release=False, test=False, test_profile="core",
          then=None, run=None, binutils=None, cache_dir=None, incremental=False, protect_dir=None,
          log_path=None, verbose=False):
    """Build native binaries using either an ephemeral scratch cache or a persistent hot cache."""
    root, destination, scratch = map(lambda p: Path(p).resolve(), (root, destination, scratch))
    scratch.mkdir(parents=True, exist_ok=True)
    flags = ["--release"] if release else []
    with tempfile.TemporaryDirectory(prefix="atlas-build-", dir=scratch) as temporary:
        stage = Path(temporary).resolve()
        if stage.parent != scratch:
            raise ValueError("invalid private build directory")
        cargo_target = Path(cache_dir).resolve() if cache_dir is not None else (stage / "target")
        if cache_dir is not None:
            cargo_target.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CARGO_TARGET_DIR=str(cargo_target), CARGO_BUILD_BUILD_DIR=str(cargo_target),
                   CARGO_INCREMENTAL=("1" if incremental else "0"), TMPDIR=str(stage), TMP=str(stage),
                   TEMP=str(stage), ATLAS_TMPDIR=str(stage), PYTHONDONTWRITEBYTECODE="1",
                   PYTEST_ADDOPTS=os.environ.get("PYTEST_ADDOPTS", "") + " -p no:cacheprovider")
        if binutils is not None:
            env["PATH"] = str(Path(binutils).resolve(strict=True)) + os.pathsep + env.get("PATH", "")
        if os.name == "nt" and not shutil.which("dlltool", path=env.get("PATH")):
            compiler = env.get("RUSTC") or "rustc"
            libdir = subprocess.check_output([compiler, "--print", "target-libdir"], env=env, cwd=root, stdin=subprocess.PIPE, text=True).strip()
            tools = Path(libdir).parent / "bin" / "self-contained"
            if (tools / "dlltool.exe").is_file():
                env["PATH"] = str(tools) + os.pathsep + env.get("PATH", "")
        if run:
            env.setdefault("ATLAS_BIN", str(cargo_target / ("release" if release else "debug") /
                                              ("atlas.exe" if os.name == "nt" else "atlas")))
            subprocess.run(run, cwd=root, env=env, stdin=subprocess.PIPE, check=True)
            return []
        cmd = ["cargo", "build", "--locked", "-p", "atlas-cli", "--bins", "--message-format=json-render-diagnostics", *flags]
        print("[atlas-build] cargo build …", file=sys.stderr)
        result = _run_logged(cmd, root, env, log_path, label="cargo build",
                             verbose=verbose, echo_prefixes=(), collect_artifacts=True)
        if result["code"]:
            _report_failure(log_path, "cargo build", result["tail"])
            raise subprocess.CalledProcessError(result["code"], cmd)
        outputs = result["outputs"]
        if not outputs or any(not f.is_file() or not f.is_relative_to(cargo_target) for f in outputs):
            raise ValueError("Cargo did not return local binary artifacts")
        if test:
            test_env = env.copy()
            for file in outputs:
                if file.name in ("atlas", "atlas.exe"):
                    test_env.setdefault("ATLAS_BIN", str(file))
            all_summaries = []
            for test_cmd in _test_commands(test_profile, flags):
                # The "full" profile runs the whole workspace in one command
                # (no -p); label it by scope instead of crashing.
                crate = test_cmd[test_cmd.index("-p") + 1] if "-p" in test_cmd else "workspace"
                print("[atlas-build] test: %s" % crate, file=sys.stderr)
                result = _run_logged(test_cmd, root, test_env, log_path, label="cargo test -p %s" % crate,
                                     verbose=verbose)
                if result["code"]:
                    _report_failure(log_path, "cargo test -p %s" % crate, result["tail"])
                    raise subprocess.CalledProcessError(result["code"], test_cmd)
                all_summaries.extend(result["summaries"])
                for line in result["summaries"]:
                    sys.stdout.write(line)
            totals = _test_totals(all_summaries)
            print("[atlas-build] tests: %(passed)d passed, %(failed)d failed, %(ignored)d ignored; log: %(log)s"
                  % {**totals, "log": log_path or "-"}, file=sys.stderr)
        published = _atomic_publish(outputs, destination)
        if protect_dir is not None:
            _atomic_publish(outputs, protect_dir)
        if then:
            subprocess.run(then, cwd=root, env=env, stdin=subprocess.PIPE, check=True)
        return published


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument(
        "--test-profile",
        choices=("fast", "core", "full"),
        default="core",
        help="Tiered Rust test scope when --test is set (default: core; full runs all 157 crates).",
    )
    p.add_argument("--cold", action="store_true", help="Build in an isolated temporary target directory instead of hot incremental cache.")
    p.add_argument("--restore", action="store_true", help="Restore protected binaries into --out-dir without rebuilding.")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--protect-dir", type=Path)
    p.add_argument("--binutils", type=Path, help="Use this installation of the target's native tools for this build.")
    p.add_argument("--verbose", action="store_true",
                   help="Stream all build/test output live (default: summaries only; full detail lands in the log file).")
    follow = p.add_mutually_exclusive_group()
    follow.add_argument("--then", nargs=argparse.REMAINDER, help="Run the following verification command using the same Cargo cache.")
    follow.add_argument("--run", nargs=argparse.REMAINDER, help="Run only the given command inside the active Cargo build directory.")
    args = p.parse_args()
    if args.run == [] or args.then == []:
        p.error("--run and --then need a command")
    project = Path(__file__).resolve().parents[1]
    target = Path(os.environ.get("CARGO_TARGET_DIR") or project / "target")
    output = args.out_dir or target / ("release" if args.release else "debug")
    protect = args.protect_dir if args.protect_dir is not None else (project / ".atlas-bin")
    scratch = Path(os.environ.get("ATLAS_WORK") or (Path(tempfile.gettempdir()) / "atlas-build")) / "tmp"
    logs_dir = scratch.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / ("build-%s.log" % datetime.now().strftime("%Y%m%d-%H%M%S"))
    if not args.verbose and not args.restore and not args.run:
        print("[atlas-build] 完整输出：%s" % log_path, file=sys.stderr)
    if args.restore:
        restored = restore_protected(protect, output)
        if not restored:
            sys.exit(1)
        print(json.dumps(restored, ensure_ascii=False))
        sys.exit(0)
    cache_dir = None if args.cold else target
    try:
        print(json.dumps(build(project, output, scratch, release=args.release, test=args.test,
                               test_profile=args.test_profile, then=args.then, run=args.run,
                               binutils=args.binutils, cache_dir=cache_dir,
                               incremental=not args.cold, protect_dir=protect,
                               log_path=log_path, verbose=args.verbose), ensure_ascii=False))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
