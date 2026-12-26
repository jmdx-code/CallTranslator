param(
    [string]$Version = "",
    [string]$BaseAppDir = "",
    [string]$UpdateRepo = "jmdx-code/CallTranslator",
    [string]$VenvDir = "",
    [string]$LlamaDir = "",
    [switch]$Clean,
    [switch]$SkipPortableZip
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ($VenvDir) {
    $ResolvedVenv = $VenvDir
} elseif (Test-Path (Join-Path $RepoRoot ".venv_light\Scripts\pyinstaller.exe")) {
    $ResolvedVenv = Join-Path $RepoRoot ".venv_light"
} else {
    $ResolvedVenv = Join-Path $RepoRoot ".venv"
}
$PyInstallerExe = Join-Path $ResolvedVenv "Scripts\pyinstaller.exe"
$PythonExe = Join-Path $ResolvedVenv "Scripts\python.exe"
if (-not (Test-Path $PyInstallerExe)) {
    # Fallback to PATH (e.g. GitHub Actions system python)
    $piCmd = Get-Command pyinstaller -ErrorAction SilentlyContinue
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($piCmd -and $pyCmd) {
        $PyInstallerExe = $piCmd.Source
        $PythonExe = $pyCmd.Source
    }
}
$SpecPath = Join-Path $RepoRoot "packaging\call_translator.spec"
$DistDir = Join-Path $RepoRoot "dist\CallTranslator"
$DistExe = Join-Path $DistDir "CallTranslator.exe"
$InternalDir = Join-Path $DistDir "_internal"
$ReleaseDir = Join-Path $RepoRoot "dist\release"
$BuildReleasePy = Join-Path $RepoRoot "scripts\build_release.py"

if (-not (Test-Path $PyInstallerExe)) {
    throw "PyInstaller not found at: $PyInstallerExe. Please install pyinstaller first."
}
if (-not (Test-Path $PythonExe)) {
    throw "Python not found at: $PythonExe."
}
Write-Host "Using build Python: $PythonExe" -ForegroundColor DarkCyan

$BenchModelsDir = Join-Path $RepoRoot "bench\models"
$BenchModelsExisted = Test-Path $BenchModelsDir
$BenchModelsBeforeCount = if ($BenchModelsExisted) {
    (Get-ChildItem -Path $BenchModelsDir -Recurse -File | Measure-Object).Count
} else { 0 }

Push-Location $RepoRoot
try {
    Write-Host "[1/6] Running PyInstaller (--onedir, Light Zero-PyTorch Shell)..." -ForegroundColor Cyan
    $PiArgs = @("--noconfirm")
    if ($Clean) { $PiArgs += "--clean" }
    $PiArgs += $SpecPath
    & $PyInstallerExe @PiArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    if (-not (Test-Path $DistExe)) {
        throw "Expected executable not found: $DistExe"
    }

    Write-Host "[2/6] Bundling silero_vad.onnx, llama-server & NOTICE.md (modelless app/ payload)..." -ForegroundColor Cyan
    $StrayModelsDir = Join-Path $DistDir "models"
    if (Test-Path $StrayModelsDir) {
        Remove-Item -Path $StrayModelsDir -Recurse -Force
    }

    # Explicitly place silero_vad.onnx into app/assets/silero_vad.onnx
    $SileroCandidates = @(
        (Join-Path $RepoRoot "assets\silero_vad.onnx"),
        (Join-Path $RepoRoot ".venv\Lib\site-packages\silero_vad\data\silero_vad.onnx"),
        (Join-Path $InternalDir "assets\silero_vad.onnx"),
        (Join-Path $InternalDir "silero_vad\data\silero_vad.onnx")
    )
    $SileroSrc = $SileroCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $SileroSrc) {
        throw "Required silero_vad.onnx missing in assets/ and _internal!"
    }
    $DstAssetsDir = Join-Path $DistDir "assets"
    New-Item -ItemType Directory -Path $DstAssetsDir -Force | Out-Null
    Copy-Item -Path $SileroSrc -Destination (Join-Path $DstAssetsDir "silero_vad.onnx") -Force

    # Bundle minimal llama-server.exe + Vulkan/GGML runtime DLLs only (skip unused CLI tools)
    $SrcLlamaDir = if ($LlamaDir) { $LlamaDir } else { Join-Path $RepoRoot "bench\tools\llama_vulkan" }
    if (-not (Test-Path (Join-Path $SrcLlamaDir "llama-server.exe"))) {
        throw "Required llama-server.exe missing in: $SrcLlamaDir"
    }
    $DstLlamaDir = Join-Path $DistDir "tools\llama_vulkan"
    if (Test-Path $DstLlamaDir) {
        Remove-Item -Path $DstLlamaDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $DstLlamaDir -Force | Out-Null
    Get-ChildItem -Path $SrcLlamaDir -File | Where-Object {
        $_.Name -eq "llama-server.exe" -or
        $_.Name -eq "LICENSE-LLVM-OpenMP" -or
        ($_.Extension -eq ".dll" -and $_.Name -notlike "llama-cli*" -and $_.Name -notlike "llama-bench*" -and $_.Name -notlike "llama-batched*" -and $_.Name -notlike "llama-completion*" -and $_.Name -notlike "llama-fit-params*" -and $_.Name -notlike "llama-perplexity*" -and $_.Name -notlike "llama-quantize*")
    } | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination $DstLlamaDir -Force
    }

    Copy-Item -Path (Join-Path $RepoRoot "NOTICE.md") -Destination (Join-Path $DistDir "NOTICE.md") -Force

    Write-Host "[3/6] Auditing dist\_internal for zero Chinese-origin packages..." -ForegroundColor Cyan
    if (-not (Test-Path $InternalDir)) {
        throw "Expected _internal directory missing: $InternalDir"
    }
    $ForbiddenNames = @(
        "rjieba",
        "pypinyin",
        "jieba",
        "zhon",
        "cn2an",
        "modelscope",
        "funasr",
        "paddleocr",
        "paddlepaddle",
        "paddle",
        "dashscope",
        "baidubce",
        "erniebot",
        "zhipuai",
        "qianfan",
        "spark_ai_python",
        "sherpa_onnx",
        "sherpa-onnx"
    )
    $Violations = @()
    Get-ChildItem -Path $InternalDir -Recurse -Force | ForEach-Object {
        $rel = $_.FullName.Substring($InternalDir.Length).TrimStart("\")
        # Exclude upstream HuggingFace transformers/models/* files (e.g. paddleocr_vl, qianfan_ocr)
        if ($rel -like "transformers\models\*" -or $rel -like "transformers/models/*") {
            return
        }
        # Exclude upstream einops framework backend adapter (einops/layers/paddle.py)
        if ($rel -eq "einops\layers\paddle.py" -or $rel -eq "einops/layers/paddle.py") {
            return
        }
        $lowerName = $_.Name.ToLowerInvariant()
        foreach ($pkg in $ForbiddenNames) {
            if ($pkg -eq "paddle") {
                # Flag any paddle package dir, dist-info, or top-level paddle.* / paddle_* without false-positives on deep adapter modules
                $isTopLevel = ($rel -notmatch '[\\/]')
                if ($_.PSIsContainer -and ($lowerName -eq "paddle" -or $lowerName.StartsWith("paddle-") -or $lowerName.StartsWith("paddle_"))) {
                    $Violations += $_.FullName
                } elseif ($isTopLevel -and ($lowerName -eq "paddle" -or $lowerName.StartsWith("paddle-") -or $lowerName.StartsWith("paddle.") -or $lowerName.StartsWith("paddle_"))) {
                    $Violations += $_.FullName
                } elseif ($lowerName.StartsWith("paddle-") -or $lowerName.StartsWith("paddle_")) {
                    $Violations += $_.FullName
                }
                continue
            }
            if ($lowerName -eq $pkg -or $lowerName.StartsWith("$pkg-") -or $lowerName.StartsWith("$pkg.") -or $lowerName.StartsWith("${pkg}_")) {
                $Violations += $_.FullName
            }
        }
    }
    if ($Violations.Count -gt 0) {
        Write-Host "Forbidden packages detected in dist\_internal:" -ForegroundColor Red
        $Violations | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        throw "Zero-Chinese-dependency bundle audit failed!"
    }
    Write-Host "  -> Audit passed: 0 forbidden packages in $InternalDir" -ForegroundColor Green

    Write-Host "[4/6] Assembling modelless release tree, portable zip, patch zip & manifest.json..." -ForegroundColor Cyan
    $ReleaseArgs = @(
        $BuildReleasePy,
        "--source-app-dir", $DistDir,
        "--output-dir", $ReleaseDir,
        "--update-repo", $UpdateRepo
    )
    if ($Version) {
        $ReleaseArgs += @("--version", $Version)
    }
    if ($BaseAppDir) {
        $ReleaseArgs += @("--base-app-dir", $BaseAppDir)
    }
    if ($SkipPortableZip) {
        $ReleaseArgs += "--skip-zip"
    }
    & $PythonExe @ReleaseArgs
    if ($LASTEXITCODE -ne 0) {
        throw "scripts\build_release.py failed with exit code $LASTEXITCODE"
    }

    $ReleasePortableDir = Join-Path $ReleaseDir "CallTranslator"
    $ReleaseExe = Join-Path $ReleasePortableDir "app\CallTranslator.exe"
    if (-not (Test-Path $ReleaseExe)) {
        throw "Expected release executable missing: $ReleaseExe"
    }

    Write-Host "[5/6] Computing modelless release bundle size & verifying bench/models intact..." -ForegroundColor Cyan
    $Stats = Get-ChildItem -Path $ReleasePortableDir -Recurse -File | Measure-Object -Property Length -Sum
    $TotalMB = [math]::Round($Stats.Sum / 1MB, 1)
    $TotalGB = [math]::Round($Stats.Sum / 1GB, 2)
    Write-Host "  -> Release portable folder size: $TotalMB MB ($TotalGB GB), $($Stats.Count) files" -ForegroundColor Green
    if ($BenchModelsExisted) {
        $BenchModelsAfterCount = (Get-ChildItem -Path $BenchModelsDir -Recurse -File | Measure-Object).Count
        if ($BenchModelsAfterCount -lt $BenchModelsBeforeCount) {
            throw "bench/models/ file count decreased during build ($BenchModelsBeforeCount -> $BenchModelsAfterCount)!"
        }
        Write-Host "  -> bench/models/ preserved intact ($BenchModelsAfterCount files)" -ForegroundColor Green
    }

    Write-Host "[6/6] Running isolated frozen preflight check (CallTranslator.exe --check, 30s timeout)..." -ForegroundColor Cyan
    $IsoRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("ct_isolated_check_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path (Join-Path $IsoRoot "data") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $IsoRoot "models") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $IsoRoot "cache") -Force | Out-Null
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $ReleaseExe
        $psi.Arguments = "--check"
        $psi.WorkingDirectory = Split-Path -Parent $ReleaseExe
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
        $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8
        $psi.CreateNoWindow = $true
        $psi.EnvironmentVariables["CALL_TRANSLATOR_PORTABLE_ROOT"] = $IsoRoot
        $psi.EnvironmentVariables["CALL_TRANSLATOR_STRICT_PORTABLE"] = "1"
        $psi.EnvironmentVariables.Remove("CALL_TRANSLATOR_DATA_DIR") | Out-Null
        $psi.EnvironmentVariables.Remove("CALL_TRANSLATOR_MODELS_DIR") | Out-Null
        $psi.EnvironmentVariables.Remove("CALL_TRANSLATOR_CACHE_DIR") | Out-Null

        $proc = [System.Diagnostics.Process]::Start($psi)
        $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        $finished = $proc.WaitForExit(30000)
        if (-not $finished) {
            try { $proc.Kill() } catch {}
            throw "Frozen preflight check timed out after 30s!"
        }
        $proc.WaitForExit()
        $CheckOut = $stdoutTask.GetAwaiter().GetResult()
        $CheckErr = $stderrTask.GetAwaiter().GetResult()
        if ($CheckOut) { Write-Host $CheckOut }
        if ($CheckErr) { Write-Host $CheckErr -ForegroundColor Yellow }
        if ($proc.ExitCode -ne 0) {
            throw "Frozen preflight check failed with exit code $($proc.ExitCode)"
        }
        $CheckJson = $CheckOut | ConvertFrom-Json
        if (-not $CheckJson.compliance_ok) {
            throw "Frozen preflight check reported compliance_ok=false"
        }
        if ($CheckJson.models_cached -notmatch '^0/\d+$') {
            throw "Frozen preflight check reported models_cached=$($CheckJson.models_cached) (expected 0/N for modelless release)"
        }
        Write-Host "  -> Frozen preflight OK: compliance_ok=$($CheckJson.compliance_ok), models_cached=$($CheckJson.models_cached), exit=$($proc.ExitCode)" -ForegroundColor Green
    }
    finally {
        if (Test-Path $IsoRoot) {
            Remove-Item -Path $IsoRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    Write-Host "SUCCESS: Modelless release artifacts ready under $ReleaseDir" -ForegroundColor Green
}
finally {
    Pop-Location
}
