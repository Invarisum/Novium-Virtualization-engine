# Build novium-nano for the wasm32-unknown-unknown target.
$ErrorActionPreference = 'Stop'
$Target = 'wasm32-unknown-unknown'

Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command rustup -ErrorAction SilentlyContinue)) {
    Write-Host "error: rustup was not found on PATH." -ForegroundColor Red
    exit 1
}

$installed = & rustup target list --installed
if ($LASTEXITCODE -ne 0) {
    Write-Host "error: failed to query installed rustup targets." -ForegroundColor Red
    exit 1
}

if ($installed -notcontains $Target) {
    Write-Host "error: Rust target '$Target' is not installed." -ForegroundColor Red
    Write-Host "Install it with: rustup target add $Target"
    exit 1
}

cargo build -p novium-nano --target $Target --release --features wasm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Expected output: target/$Target/release/novium_nano.wasm"
