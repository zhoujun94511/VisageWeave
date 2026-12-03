<#
.SYNOPSIS
    Build VisageWeave Android APK (local-first Gradle cache & --offline).
.PARAMETER Release
    Build release APK instead of debug APK.
.PARAMETER Install
    Install the built APK to a connected ADB device after build.
#>
param(
    [switch]$Release,
    [switch]$Install
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$AndroidDir = Join-Path $RepoRoot "apps\android"

function Find-LocalGradle {
    $gradleUserHome = $env:GRADLE_USER_HOME
    if (-not $gradleUserHome) {
        $gradleUserHome = [Environment]::GetEnvironmentVariable("GRADLE_USER_HOME", "User")
    }
    if (-not $gradleUserHome) {
        $gradleUserHome = Join-Path $env:USERPROFILE ".gradle"
    }

    $distsRoot = Join-Path $gradleUserHome "wrapper\dists"
    if (Test-Path $distsRoot) {
        $cached = Get-ChildItem -Path $distsRoot -Filter "gradle.bat" -Recurse -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($cached) {
            return $cached.FullName
        }
    }

    $cmd = Get-Command gradle -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    throw "No local Gradle binary found under $distsRoot or PATH. Please open apps/android in Android Studio once or install Gradle."
}

$gradlew = Join-Path $AndroidDir "gradlew.bat"
if (Test-Path $gradlew) {
    $gradleBin = $gradlew
} else {
    $gradleBin = Find-LocalGradle
}
$task = if ($Release) { "assembleRelease" } else { "assembleDebug" }
$variant = if ($Release) { "release" } else { "debug" }

Write-Host "[VisageWeave Android] Using Gradle: $gradleBin"
Write-Host "[VisageWeave Android] Running $task --offline ..."

Push-Location $AndroidDir
try {
    $output = & $gradleBin $task --offline 2>&1
    $exitCode = $LASTEXITCODE
    $output | ForEach-Object { Write-Host $_ }

    if ($exitCode -ne 0) {
        $joined = $output -join "`n"
        if ($joined -match "No cached version of .* available for offline mode") {
            Write-Warning "[VisageWeave Android] Missing cached transitive dependency; falling back to online resolution once..."
            & $gradleBin $task
            if ($LASTEXITCODE -ne 0) {
                throw "Gradle $task failed with exit code $LASTEXITCODE"
            }
        } else {
            throw "Gradle $task --offline failed with exit code $exitCode"
        }
    }
}
finally {
    Pop-Location
}

$apkDir = Join-Path $AndroidDir "app\build\outputs\apk\$variant"
$apk = Get-ChildItem -Path $apkDir -Filter "*.apk" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $apk) {
    throw "APK not found under $apkDir"
}

Write-Host "[VisageWeave Android] Built APK: $($apk.FullName) ($([math]::Round($apk.Length / 1MB, 2)) MB)"

if ($Install) {
    $adb = Get-Command adb -ErrorAction SilentlyContinue
    if (-not $adb) { throw "adb not found in PATH" }
    Write-Host "[VisageWeave Android] Installing via adb..."
    & $adb.Source install -r $apk.FullName
    if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
}
