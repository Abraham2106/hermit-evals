# One-time, idempotent setup. Git cannot run this on clone.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv sync --extra dev
} else {
    $python = $null
    foreach ($candidate in @("python", "py")) {
        if (Get-Command $candidate -ErrorAction SilentlyContinue) {
            $python = $candidate
            break
        }
    }
    if (-not $python) {
        throw "Python 3.11+ is required. Install Python, or install uv from https://docs.astral.sh/uv/"
    }
    if ($python -eq "py") {
        & py -3 -m venv .venv
    } else {
        & python -m venv .venv
    }
    .\.venv\Scripts\python -m pip install --upgrade pip
    .\.venv\Scripts\python -m pip install -e ".[dev]"
}

.\.venv\Scripts\python evals/scripts/validate
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m hermit_evals run --dry-run --set all --runs-dir runs/setup-smoke
Write-Host "setup ok"
