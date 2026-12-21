# Versions, checksums and folders shared by the adviser scripts.
# To update llama.cpp, change the release and copy the sizes and SHA-256 digests
# from https://github.com/ggml-org/llama.cpp/releases.
$LlamaRelease = 'b13568'
$LlamaAssets = @(
    @{ File = "llama-$LlamaRelease-bin-win-cuda-12.4-x64.zip"; Bytes = 407682916; Sha256 = '5f8e9354021cd1287c36e74649e560dda15c5c6f57abe8a7dbf3ea6692c2e5f2' }
    @{ File = 'cudart-llama-bin-win-cuda-12.4-x64.zip'; Bytes = 391443627; Sha256 = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6' }
)
# Space for the ZIP files and the extracted program together.
$ProgramDiskBytes = 3e9
# Minimum Windows driver for CUDA 12.4.
$MinimumDriver = '551.61'

$AdviserModels = @{
    '4b' = @{
        File = 'Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
        Url = 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
        Bytes = 2889514080
        Sha256 = '5bde5e9d883622acb02bf77fe7dcbc56a8b9a9ad4be78a72ca23a532658b4ecb'
        Alias = 'adviser-qwen3-4b'
        GpuLayers = 'all'
        VideoMemoryMiB = 6000
        ServerOptions = @()
    }
    '8b' = @{
        File = 'Qwen3-8B-Q4_K_M.gguf'
        Url = 'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf'
        Bytes = 5027783488
        Sha256 = 'd98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785'
        Alias = 'adviser-qwen3-8b'
        GpuLayers = 'auto'
        VideoMemoryMiB = 8000
        # Answer without thinking first; start-server.ps1 -Thinking changes this.
        ServerOptions = @('--reasoning-budget', '0')
    }
}

# Accept a short name above, or a Hugging Face GGUF repository as owner/name[:quantization].
function Test-CustomModel([string]$Model) {
    if ($AdviserModels.ContainsKey($Model)) { return $false }
    if ($Model -notmatch '^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(:[A-Za-z0-9][\w.-]*)?$') {
        throw "Unknown model '$Model'. Use 4b, 8b or a Hugging Face GGUF model such as unsloth/gemma-3-4b-it-GGUF:Q4_K_M."
    }
    return $true
}

function Get-AdviserPaths([string]$InstallDir, [string]$Model) {
    if ($InstallDir) {
        $root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)
    } else {
        $root = Join-Path (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path '.local-llm'
    }
    $models = Join-Path $root 'models'
    $record = $null
    if (Test-CustomModel $Model) {
        # setup.ps1 records the exact file it chose, so starting the model needs no internet.
        $repository, $quantization = $Model.Split(':')
        if (-not $quantization) { $quantization = 'default' }
        $models = Join-Path $models $repository.Replace('/', '--')
        $record = Join-Path $models "$quantization.json"
        $settings = $null
        if (Test-Path -LiteralPath $record) { $settings = Get-Content -LiteralPath $record -Raw -Encoding UTF8 | ConvertFrom-Json }
    } else {
        $settings = $AdviserModels[$Model]
    }
    $program = Join-Path $root "llama-$LlamaRelease"
    $modelFile = $null
    if ($settings) { $modelFile = Join-Path $models $settings.File }
    return @{
        Root = $root
        Program = $program
        Server = Join-Path $program 'llama-server.exe'
        Models = $models
        Downloads = Join-Path $root 'downloads'
        ModelFile = $modelFile
        Record = $record
        Settings = $settings
    }
}

# Find the requested GGUF file, its size and its checksum on Hugging Face.
function Find-HuggingFaceModel([string]$Model) {
    $repository, $quantization = $Model.Split(':')
    $page = "https://huggingface.co/$repository"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    try {
        $info = Invoke-RestMethod -Uri "https://huggingface.co/api/models/$repository" -TimeoutSec 60
        $files = Invoke-RestMethod -Uri "https://huggingface.co/api/models/$repository/tree/$($info.sha)?recursive=true" -TimeoutSec 60
    } catch {
        throw "Could not find $repository on Hugging Face. Check the name at $page and your internet connection. Details: $($_.Exception.Message)"
    }
    if ($info.gated) { throw "$repository needs a Hugging Face account and permission, which this script does not support. Choose another repository." }
    # mmproj files add image support; numbered files are parts of one very large model.
    $files = @($files | Where-Object { $_.path -like '*.gguf' -and $_.lfs -and $_.path -notmatch 'mmproj|-\d{5}-of-\d{5}\.gguf$' })
    if ($files.Count -eq 0) { throw "$repository has no single-file GGUF models. Look for a repository with GGUF in its name." }
    $wanted = $quantization
    if (-not $wanted) { $wanted = 'Q4_K_M' }
    $found = @($files | Where-Object { $_.path -match ('(^|[-._/])' + [regex]::Escape($wanted) + '\.gguf$') })
    if ($found.Count -eq 0 -and -not $quantization -and $files.Count -eq 1) { $found = $files }
    if ($found.Count -ne 1) {
        Write-Host "Files in ${repository}:"
        $files | ForEach-Object { Write-Host ("  {0} ({1:N2} GB)" -f $_.path, ($_.size / 1e9)) }
        throw "Could not choose one file for '$wanted'. Add the ending of a file above, for example -Model ${repository}:Q8_0."
    }
    $file = $found[0]
    $name = Split-Path $file.path -Leaf
    $urlPath = ($file.path.Split('/') | ForEach-Object { [uri]::EscapeDataString($_) }) -join '/'
    return [pscustomobject]@{
        File = $name
        Url = "$page/resolve/$($info.sha)/$urlPath"
        Bytes = [long]$file.size
        Sha256 = $file.lfs.oid
        Alias = $name.Substring(0, $name.Length - 5).ToLowerInvariant()
        GpuLayers = 'auto'
        # A rough estimate: the file, its working memory and what Windows uses.
        VideoMemoryMiB = [int]($file.size / 1MB * 1.2 + 1500)
        # Answer without thinking first; start-server.ps1 -Thinking changes this.
        ServerOptions = @('--reasoning', 'off')
    }
}
