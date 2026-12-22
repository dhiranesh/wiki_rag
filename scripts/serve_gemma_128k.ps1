[CmdletBinding()]
param(
    [string]$ServerPath,
    [int]$Port = 1235,
    [ValidateRange(0, 42)][int]$GpuLayers = 6
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
if (-not $ServerPath) {
    $ServerPath = Join-Path $root 'storage\llama-cpp-b13368\llama-server.exe'
}
$model = Join-Path $root 'models_gemma\gemma-4-E4B-it-Q4_K_M.gguf'
if (-not (Test-Path -LiteralPath $ServerPath -PathType Leaf)) { throw "llama-server is missing at $ServerPath" }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "Gemma GGUF is missing at $model" }

& $ServerPath --model $model --alias 'google/gemma-4-e4b' --host 127.0.0.1 --port $Port `
    --ctx-size 131072 --parallel 1 --no-context-shift --reasoning off `
    --n-gpu-layers $GpuLayers --no-kv-offload --cache-type-k q8_0 --cache-type-v q8_0 `
    --cache-ram 0 --batch-size 512 --ubatch-size 128 --flash-attn on --threads 8
exit $LASTEXITCODE
