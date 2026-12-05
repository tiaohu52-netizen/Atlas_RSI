param(
    [switch] $SkipBuild,
    [switch] $PreparedBuild,
    [string] $TargetDir = $env:CARGO_TARGET_DIR
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$log = Join-Path $workspace 'logs\accept-p-series.log'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null
"=== P 系列验收 $(Get-Date -Format o) ===" | Set-Content -LiteralPath $log

function Step([string] $name, [scriptblock] $body) {
    "`n--- $name ---" | Tee-Object -FilePath $log -Append
    & $body 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        "FAILED: $name (exit $LASTEXITCODE)" | Tee-Object -FilePath $log -Append
        throw "验收门在 `$name` 失败；不要继续往下跑，先修根因。"
    }
    "ok: $name" | Tee-Object -FilePath $log -Append
}

$py = $env:ATLAS_PYTHON
if (-not $py) {
    $venv = Join-Path $workspace '.venv/Scripts/python.exe'
    $py = if (Test-Path -LiteralPath $venv) { $venv } else { (Get-Command python -ErrorAction Stop).Source }
}
if (-not $PreparedBuild) {
    if ($TargetDir) { $env:CARGO_TARGET_DIR = $TargetDir }
    $info = & cargo metadata --manifest-path (Join-Path $workspace 'Cargo.toml') --format-version 1 --no-deps
    if ($LASTEXITCODE -ne 0) { throw 'Cargo could not resolve the workspace.' }
    $TargetDir = ($info | ConvertFrom-Json).target_directory
    if (-not $SkipBuild) {
        $env:CARGO_NET_OFFLINE = 'true'
        $shellPath = (Get-Process -Id $PID).Path
        & $py -B (Join-Path $workspace 'scripts/build_atlas.py') --out-dir (Join-Path $TargetDir 'debug') --then $shellPath -NoProfile -File $PSCommandPath -PreparedBuild -TargetDir $TargetDir
        exit $LASTEXITCODE
    }
}
if (-not $env:ATLAS_BIN) { $env:ATLAS_BIN = Join-Path $TargetDir 'debug/atlas.exe' }
$env:ATLAS_PYTHON = $py
$env:PYTHONIOENCODING = 'utf-8'
$env:ATLAS_ROOT = $workspace
$env:PYTHONPATH = (@($workspace, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator

Push-Location $workspace
try {
    if (-not $SkipBuild) {
        Step 'cargo test --workspace --lib' { cargo test --offline --workspace --lib --no-fail-fast }
        Step 'cargo test 重 crate（assembly/check/cli/registry）' {
            cargo test --offline -p atlas-assembly -p atlas-check -p atlas-cli -p atlas-registry --no-fail-fast
        }
        Step 'cargo test 五轻 crate（capability/foundry/proposition/recursion/registry）' {
            cargo test --offline -p atlas-capability -p atlas-foundry -p atlas-proposition -p atlas-recursion --no-fail-fast
        }
    }

    if (-not (Test-Path -LiteralPath $env:ATLAS_BIN)) { throw "缺二进制 $env:ATLAS_BIN；先跑构建（不要 -SkipBuild）" }

    # —— 生成链重导（Rust/2 与 generated/1 的已知临时漂移在这里收口）——
    Step 'schema 全量重导' { & $env:ATLAS_BIN schema --all --out (Join-Path $workspace 'schemas') }
    Step 'Python 契约重导与核对' {
        & $env:ATLAS_BIN tool gen_python_contract
        if ($LASTEXITCODE -ne 0) { throw 'Python 契约生成失败' }
        & $env:ATLAS_BIN tool gen_python_contract --check
    }
    Step '组件矩阵重导' {
        $catalogFile = Join-Path $TargetDir 'component-catalog.json'
        $rulesFile = Join-Path $TargetDir 'check-rules.json'
        $schemasFile = Join-Path $TargetDir 'schema-kinds.tsv'
        & $env:ATLAS_BIN component catalog --out $catalogFile
        if ($LASTEXITCODE -ne 0) { throw '组件目录导出失败' }
        & $env:ATLAS_BIN check --list-rules --json | Set-Content -LiteralPath $rulesFile -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw '规则列表导出失败' }
        & $env:ATLAS_BIN schema --list | Set-Content -LiteralPath $schemasFile -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw '契约列表导出失败' }
        $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm zzz'
        $matrixFile = Join-Path $TargetDir 'component-contract-matrix.md'
        & $py scripts/component_matrix.py $catalogFile $rulesFile $schemasFile $matrixFile $stamp schemas
    }
    Step '公式执行清单重导（§5.2；未决或空绑定即失败）' { & $py scripts/gen_formula_execution_manifest.py }
    Step '执行清单确定性（两次重导逐字节相同）' {
        $manifest = Join-Path $workspace 'integration/formula_execution_manifest.json'
        $before = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash
        & $py scripts/gen_formula_execution_manifest.py
        if ($LASTEXITCODE -ne 0) { throw '执行清单派生失败（存在未决项或空端口绑定）' }
        $after = (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash
        if ($before -ne $after) { throw '执行清单重导不确定：两次内容不同' }
    }
    Step '文档链接快照重导与核对' {
        & $env:ATLAS_BIN tool doc_links
        if ($LASTEXITCODE -ne 0) { throw '文档链接快照生成失败' }
        & $env:ATLAS_BIN tool doc_links --check
    }

    # —— 静态闸（本轮已跑绿，验收再跑一次确认重导后仍绿）——
    Step 'discipline 14 规则' { & $py -c "import sys; sys.path.insert(0,'.'); from atlas_runtime import discipline; r=discipline.run(); print('ok=',r['ok'],'violations=',len(r['violations'])); [print(v) for v in r['violations']]; sys.exit(0 if r['ok'] else 1)" }
    Step 'PY 标准闸（PY-1..PY-10，债务上限 0）' {
        & $py -c "import sys; sys.path.insert(0,'scripts'); import py_standard_gate as g; sys.exit(g.main(['--root','.','--baseline','integration/python_standard_baseline.json']))"
    }
    Step 'Python 结构闸' { & $py -m pytest integration/tests -q }
    Step 'atlas_runtime 测试' { & $py -m pytest atlas_runtime/tests -q }
    if (-not $SkipBuild) {
        Step '跨层递归 CLI 与 Catalog 回归' {
            cargo test --offline --locked -p atlas-cli --test recursion
        }
    }

    # —— 计数（写进文档的数字必须从这里来，不手抄）——
    Step '计数：schema/规则/文件' {
        & $env:ATLAS_BIN schema --list | Measure-Object -Line
        & $env:ATLAS_BIN check --list-rules --json | & $py -c "import json,sys; d=json.load(sys.stdin); print('rules=',len(d) if isinstance(d,list) else len(d.get('rules',[])))"
        (Get-ChildItem -LiteralPath (Join-Path $workspace 'schemas') -Filter *.json).Count
    }

    # —— 目录注册检查 ——
    Step '新 operation 在目录里' {
        $catalog = & $env:ATLAS_BIN component catalog --json | Out-String
        $need = @('capability.collect_receipts','capability.basis_cost_select','recursion.next','recursion.improve_kernel','recursion.collect_gate_evidence','foundry.summarize_killrate','check.measure_killrate')
        $missing = @($need | Where-Object { $catalog -notmatch [regex]::Escape($_) })
        "missing = $($missing -join ', ')" | Tee-Object -FilePath $log -Append
        if ($missing.Count -gt 0) { $global:LASTEXITCODE = 1 } else { $global:LASTEXITCODE = 0 }
    }

    "`n=== 验收通过。target 目录占用： ===" | Tee-Object -FilePath $log -Append
    $size = (Get-ChildItem -LiteralPath $TargetDir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum / 1GB
    "{0:N2} GB" -f $size | Tee-Object -FilePath $log -Append
}
finally {
    Pop-Location
}
