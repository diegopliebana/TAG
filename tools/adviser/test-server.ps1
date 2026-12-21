# Ask the running local adviser model one question and print its answer.
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8081
)

$ErrorActionPreference = 'Stop'
$address = "http://127.0.0.1:$Port"
$request = @{
    messages = @(
        @{ role = 'system'; content = 'Answer in at most two sentences.' }
        @{ role = 'user'; content = 'Why does communication help in cooperative board games?' }
    )
    max_tokens = 120
    temperature = 0
} | ConvertTo-Json -Depth 5

try {
    $models = Invoke-RestMethod -Uri "$address/v1/models" -TimeoutSec 10
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $reply = Invoke-RestMethod -Uri "$address/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $request -TimeoutSec 120
} catch {
    throw "No answer from $address. Check that start-server.ps1 is still running and uses port $Port. Details: $($_.Exception.Message)"
}
Write-Host "Model: $($models.data[0].id)"
Write-Host "Answer: $($reply.choices[0].message.content)"
Write-Host ("Time: {0:N1} seconds" -f $timer.Elapsed.TotalSeconds)
