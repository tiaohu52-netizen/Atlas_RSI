param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $CargoArgs
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$targetInfo = & cargo metadata --manifest-path (Join-Path $workspace 'Cargo.toml') --format-version 1 --no-deps
if ($LASTEXITCODE -ne 0) { throw 'Cargo could not resolve the workspace.' }
$target = ($targetInfo | ConvertFrom-Json).target_directory
if (-not $env:ATLAS_BIN -and (Test-Path -LiteralPath (Join-Path $target 'debug/atlas.exe'))) {
    $env:ATLAS_BIN = Join-Path $target 'debug/atlas.exe'
}
if (-not $env:ATLAS_PYTHON) {
    $venv = Join-Path $workspace '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $venv) { $env:ATLAS_PYTHON = $venv }
}

Push-Location $workspace
try {
    $python = if ($env:ATLAS_PYTHON) { $env:ATLAS_PYTHON } else { (Get-Command python -ErrorAction Stop).Source }
    & $python -B scripts/build_atlas.py --run cargo test --offline --locked @CargoArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
