<#
.SYNOPSIS
    Package VisageWeave Desktop (PySide6) using PyInstaller.
.PARAMETER OneFile
    Produce a single executable instead of an onedir bundle.
.PARAMETER InstallPyInstaller
    Automatically install pyinstaller into .venv if missing.
#>
param(
    [switch]$OneFile,
    [switch]$InstallPyInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}

& $PyExe -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    if ($InstallPyInstaller) {
        Write-Host "[VisageWeave Desktop] Installing pyinstaller into .venv..."
        & $PyExe -m pip install pyinstaller
        if ($LASTEXITCODE -ne 0) { throw "Failed to install pyinstaller" }
    } else {
        throw "PyInstaller is not installed in .venv. Re-run with -InstallPyInstaller or run: .\.venv\Scripts\python.exe -m pip install pyinstaller"
    }
}

$DistDir = Join-Path $RepoRoot "dist\desktop"
$WorkDir = Join-Path $RepoRoot "build\desktop_pyinstaller"
$SpecDir = $WorkDir
$Entry = Join-Path $RepoRoot "apps\desktop\launcher.py"

$argsList = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--windowed",
    "--name", "VisageWeaveDesktop",
    "--distpath", $DistDir,
    "--workpath", $WorkDir,
    "--specpath", $SpecDir,
    "--paths", $RepoRoot,
    "--icon", (Join-Path $RepoRoot "assets\icon\app_icon.ico"),
    "--add-data", "$(Join-Path $RepoRoot 'assets\presets');assets\presets",
    "--add-data", "$(Join-Path $RepoRoot 'assets\icon');assets\icon",
    "--collect-submodules", "aiortc",
    "--collect-submodules", "av",
    "--collect-submodules", "onnxruntime"
)

if ($OneFile) {
    $argsList += "--onefile"
} else {
    $argsList += "--onedir"
}
$argsList += $Entry

Write-Host "[VisageWeave Desktop] Packaging $Entry -> $DistDir ..."
Push-Location $RepoRoot
try {
    & $PyExe @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "[VisageWeave Desktop] Done. Output directory: $DistDir"
