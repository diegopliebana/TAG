# Download llama.cpp and a local adviser model. No administrator rights are needed.
param(
    # 4b, 8b or a Hugging Face GGUF model: owner/name or owner/name:quantization.
    [string]$Model = '4b',
    [string]$InstallDir,
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
# Invoke-WebRequest and Expand-Archive are much slower while drawing progress.
$ProgressPreference = 'SilentlyContinue'
. (Join-Path $PSScriptRoot 'common.ps1')
$paths = Get-AdviserPaths $InstallDir $Model
$settings = $paths.Settings
if (-not $settings -and -not $Check) {
    $settings = Find-HuggingFaceModel $Model
    $paths.ModelFile = Join-Path $paths.Models $settings.File
    Write-Host "Model: $($settings.File)"
}
$curl = Join-Path $env:SystemRoot 'System32/curl.exe'

function Test-Checksum([string]$Path, [string]$Sha256) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Sha256
}

# Keep an unfinished download as .part, so that running the script again resumes it.
function Get-VerifiedFile([string]$Url, [string]$Path, [string]$Sha256, [long]$Bytes) {
    $name = Split-Path $Path -Leaf
    $part = "$Path.part"
    $have = 0
    if (Test-Path -LiteralPath $part) { $have = (Get-Item -LiteralPath $part).Length }
    if ($have -lt $Bytes) {
        Write-Host ("Downloading {0} ({1:N2} GB)..." -f $name, ($Bytes / 1e9))
        & $curl --location --fail --retry 3 --continue-at - --output $part $Url
        if ($LASTEXITCODE -ne 0) { throw "Download of $name failed (curl exit code $LASTEXITCODE). Run this script again to resume it." }
    }
    Write-Host "Checking $name..."
    if (-not (Test-Checksum $part $Sha256)) {
        Remove-Item -LiteralPath $part -Force
        throw "$name did not match its expected checksum and was deleted. Run this script again to download it."
    }
    Move-Item -LiteralPath $part -Destination $Path -Force
}

$problems = New-Object System.Collections.Generic.List[string]
if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
    $problems.Add('This script supports 64-bit Intel/AMD Windows only.')
}
if (-not (Test-Path -LiteralPath $curl)) { $problems.Add('curl.exe is missing. Update Windows 10 or 11.') }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $problems.Add('NVIDIA driver: nvidia-smi was not found. Install the driver from https://www.nvidia.com/Download/index.aspx and restart.')
} else {
    $gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) {
        $problems.Add('NVIDIA driver: nvidia-smi could not read the graphics card. Reinstall the driver and restart.')
    } else {
        $name, $driver, $memory = $gpu[0].Split(',') | ForEach-Object { $_.Trim() }
        Write-Host "Graphics card: $name, $memory MiB, driver $driver"
        if ([version]$driver -lt [version]$MinimumDriver) {
            $problems.Add("NVIDIA driver: version $MinimumDriver or later is needed. Update it from https://www.nvidia.com/Download/index.aspx and restart.")
        }
        if ($settings -and [int]$memory -lt $settings.VideoMemoryMiB) {
            Write-Host "Note: this model works best with about $($settings.VideoMemoryMiB) MiB of video memory. It may run slowly here, or not at all."
        }
    }
}

$needProgram = -not (Test-Path -LiteralPath $paths.Server)
$needModel = -not $paths.ModelFile -or -not (Test-Path -LiteralPath $paths.ModelFile)

if ($Check) {
    if ($needProgram) { $problems.Add("llama.cpp ${LlamaRelease}: run .\tools\adviser\setup.ps1") }
    if ($needModel) { $problems.Add("Model ${Model}: run .\tools\adviser\setup.ps1 -Model $Model") }
    if ($problems.Count -gt 0) {
        Write-Host 'Missing requirements:'
        $problems | ForEach-Object { Write-Host "  $_" }
        exit 1
    }
    Write-Host "Ready. Files are in $($paths.Root)"
    exit 0
}

if ($problems.Count -gt 0) {
    $problems | ForEach-Object { Write-Host "Missing: $_" }
    throw 'Fix the problems above, then run this script again.'
}

New-Item -ItemType Directory -Force $paths.Downloads, $paths.Models | Out-Null

$needed = 0
if ($needProgram) { $needed += $ProgramDiskBytes }
if ($needModel) { $needed += $settings.Bytes }
$free = (New-Object System.IO.DriveInfo ([IO.Path]::GetPathRoot($paths.Root))).AvailableFreeSpace
if ($free -lt $needed) {
    throw ("Not enough disk space in {0}: {1:N1} GB needed, {2:N1} GB free. Choose another folder with -InstallDir." -f $paths.Root, ($needed / 1e9), ($free / 1e9))
}

if ($needProgram) {
    # Extract to a temporary folder first, so an interrupted run never looks complete.
    $staging = "$($paths.Program).partial"
    if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    foreach ($asset in $LlamaAssets) {
        $zip = Join-Path $paths.Downloads $asset.File
        if (-not (Test-Path -LiteralPath $zip)) {
            Get-VerifiedFile "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaRelease/$($asset.File)" $zip $asset.Sha256 $asset.Bytes
        }
        Write-Host "Extracting $($asset.File)..."
        Expand-Archive -LiteralPath $zip -DestinationPath $staging -Force
    }
    if (-not (Test-Path -LiteralPath (Join-Path $staging 'llama-server.exe'))) {
        throw "llama-server.exe was not found in the extracted files in $staging."
    }
    Move-Item -LiteralPath $staging -Destination $paths.Program
    foreach ($asset in $LlamaAssets) { Remove-Item -LiteralPath (Join-Path $paths.Downloads $asset.File) -Force }
} else {
    Write-Host "llama.cpp $LlamaRelease is already installed."
}

# Record the choice before downloading, so that a resumed download uses the same file.
if ($paths.Record -and -not (Test-Path -LiteralPath $paths.Record)) {
    $settings | ConvertTo-Json | Set-Content -LiteralPath $paths.Record -Encoding UTF8
}
if ($needModel) {
    Get-VerifiedFile $settings.Url $paths.ModelFile $settings.Sha256 $settings.Bytes
} else {
    Write-Host "$($settings.File) is already downloaded."
}

Write-Host ''
Write-Host "Setup complete. Files are in $($paths.Root)"
$start = '.\tools\adviser\start-server.ps1'
if ($Model -ne '4b') { $start += " -Model $Model" }
if ($InstallDir) { $start += " -InstallDir '$InstallDir'" }
Write-Host "Start the model with: $start"
if ($Model -ne '4b') { Write-Host "In the adviser experiment, add: --model $($settings.Alias)" }
