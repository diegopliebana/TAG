# Start the local adviser model. Keep the window open; press Ctrl+C to stop it.
param(
    # The same name used with setup.ps1.
    [string]$Model = '4b',
    [ValidateRange(1, 65535)]
    [int]$Port = 8081,
    [ValidateRange(512, 131072)]
    [int]$Context = 4096,
    [string]$GpuLayers,
    # Let a thinking model reason before it answers.
    [switch]$Thinking,
    [string]$InstallDir
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$paths = Get-AdviserPaths $InstallDir $Model
$settings = $paths.Settings
foreach ($file in @($paths.Server, $paths.ModelFile)) {
    if (-not $file -or -not (Test-Path -LiteralPath $file)) {
        throw "llama.cpp or the model $Model is not installed in $($paths.Root). Run .\tools\adviser\setup.ps1 -Model $Model first, with the same -InstallDir if you used one."
    }
}
if ($Thinking -and $Model -eq '4b') {
    throw 'The default model cannot think. Use -Thinking with a model that can, such as -Model Qwen/Qwen3-8B-GGUF.'
}
$serverOptions = $settings.ServerOptions
if ($Thinking) { $serverOptions = @('--reasoning', 'on') }
if (-not $GpuLayers) { $GpuLayers = $settings.GpuLayers }

$listeners = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
if ($listeners | Where-Object { $_.Port -eq $Port }) {
    throw "Port $Port is already in use. Choose another one, for example -Port 8082, and use it in the other commands too."
}

Write-Host "Starting $($settings.Alias) at http://127.0.0.1:$Port"
if ($Model -ne '4b') { Write-Host "In the adviser experiment, add: --model $($settings.Alias)" }
Write-Host 'Leave this window open. Press Ctrl+C to stop the model.'
$options = @('-m', $paths.ModelFile, '-c', $Context, '-np', 1, '-ngl', $GpuLayers,
    '--alias', $settings.Alias, '--host', '127.0.0.1', '--port', $Port) + $serverOptions
& $paths.Server @options
if ($LASTEXITCODE -ne 0) { throw "The model server stopped with code $LASTEXITCODE." }
