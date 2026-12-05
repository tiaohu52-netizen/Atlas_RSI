import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.build_atlas import build, restore_protected


@pytest.mark.parametrize("exit_code",[0,1])
def test_ir_dispatch_releases_its_files_and_preserves_the_requested_copy(tmp_path,monkeypatch,exit_code):
    from atlas_runtime import ir_doc
    monkeypatch.setattr(ir_doc.tempfile,"tempdir",str(tmp_path))
    def compute(args,**kwargs):
        if not exit_code:
            Path(args[-1]).write_text('{"value":42}')
        return subprocess.CompletedProcess(args,exit_code,stdout="",stderr="intentional failure" if exit_code else "")
    monkeypatch.setattr(ir_doc.subprocess,"run",compute)
    kept=tmp_path/"kept.json"
    if exit_code:
        with pytest.raises(ir_doc.IrDocError,match="intentional failure"):
            ir_doc.dispatch({"id":"test"},binary="atlas",keep=kept)
    else:
        assert ir_doc.dispatch({"id":"test"},binary="atlas",keep=kept)=={"value":42}
    assert list(tmp_path.iterdir())==[kept] and json.loads(kept.read_bytes())=={"id":"test"}


def test_package_publish_retries_a_sharing_lock_and_keeps_existing_output(tmp_path, monkeypatch):
    from scripts import package_atlas
    staging, target = tmp_path/"stage", tmp_path/"done"
    staging.mkdir()
    original = Path.rename
    attempts = []
    def briefly_locked(source, destination):
        attempts.append(source)
        if len(attempts) == 1:
            exc = PermissionError("sharing violation")
            exc.winerror = 32
            raise exc
        return original(source,destination)
    monkeypatch.setattr(Path,"rename",briefly_locked)
    package_atlas.publish(staging,target)
    assert target.is_dir() and attempts == [staging,staging]
    staging.mkdir()
    with pytest.raises(FileExistsError):
        package_atlas.publish(staging,target)
    assert staging.is_dir() and target.is_dir()


@pytest.mark.skipif(shutil.which("cargo") is None, reason="requires the native Rust toolchain")
def test_publish_and_failed_rebuild_both_remove_only_their_own_cache(tmp_path):
    project, scratch, out = (tmp_path/name for name in ("project","scratch","out"))
    (project/"src").mkdir(parents=True)
    (project/"Cargo.toml").write_text('[package]\nname="atlas-cli"\nversion="0.1.0"\nedition="2021"\n[workspace]\n')
    source = project/"src/main.rs"
    source.write_text('fn main() { println!("ready"); }')
    subprocess.run(["cargo","generate-lockfile","--offline"], cwd=project, stdin=subprocess.PIPE, check=True)
    scratch.mkdir()
    marker = scratch/"other-run"
    marker.write_text("keep")
    # The project under test is a synthetic single-crate project: the "core"
    # profile would run the real workspace crates (absent here), so use the
    # profile that runs the project being built and keep build()'s
    # "build then test" path covered.
    files = build(project, out, scratch, test=True, test_profile="full")
    exe, = [f for f in files if Path(f).stem == "atlas-cli" and Path(f).suffix in ("", ".exe")]
    assert subprocess.check_output([exe], text=True).strip() == "ready"
    assert list(scratch.iterdir()) == [marker] and not (project/"target").exists()
    original = Path(exe).read_bytes()
    source.write_text("compile_error!(\"test failure\");")
    with pytest.raises(subprocess.CalledProcessError):
        build(project, out, scratch)
    assert list(scratch.iterdir()) == [marker] and Path(exe).read_bytes() == original


@pytest.mark.skipif(shutil.which("cargo") is None, reason="requires the native Rust toolchain")
def test_hot_cache_protects_and_restores_binaries_when_target_is_wiped(tmp_path):
    project, scratch, cache, protect = (
        tmp_path / name for name in ("project", "scratch", "cache", "protect")
    )
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname="atlas-cli"\nversion="0.1.0"\nedition="2021"\n[workspace]\n'
    )
    (project / "src/main.rs").write_text('fn main() { println!("hot-ok"); }')
    subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=project, stdin=subprocess.PIPE, check=True)
    out = cache / "debug"
    files = build(
        project,
        out,
        scratch,
        cache_dir=cache,
        incremental=True,
        protect_dir=protect,
    )
    exe, = [f for f in files if Path(f).stem == "atlas-cli" and Path(f).suffix in ("", ".exe")]
    protected_exe = protect / Path(exe).name
    assert protected_exe.is_file()
    assert subprocess.check_output([protected_exe], text=True).strip() == "hot-ok"
    shutil.rmtree(cache)
    assert protected_exe.is_file()
    restored = restore_protected(protect, out)
    assert restored == [str(out / Path(exe).name)]
    assert subprocess.check_output([out / Path(exe).name], text=True).strip() == "hot-ok"


def test_build_driver_never_hands_its_stdin_to_a_child(tmp_path):
    """cargo 与 rustc 的 target-info 探测以 `-` 读 stdin；子进程继承父进程 stdin 时，
    会把上一条命令留在控制台上的输出当 Rust 源码解析，构建随机失败。"""
    probe = tmp_path / "probe.py"
    probe.write_text("import sys\nprint('READ:' + repr(sys.stdin.read()))\n", encoding="utf-8")
    driver = "\n".join((
        "import json, os, sys",
        "sys.path.insert(0, %r)" % str(ROOT),
        "from scripts.build_atlas import _run_logged",
        "result = _run_logged([sys.executable, %r], %r, dict(os.environ), None, label='probe')"
        % (str(probe), str(tmp_path)),
        "sys.stdout.write(json.dumps({'code': result['code'], 'tail': ''.join(result['tail'])}))",
    ))
    proc = subprocess.run([sys.executable, "-c", driver], cwd=ROOT,
                          input="Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.24s\n",
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["code"] == 0
    assert "READ:''" in payload["tail"], payload["tail"]
