# Build a release nve binary and install it to %LOCALAPPDATA%\Novium\bin.
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Error "cargo not found; install Rust stable from https://rustup.rs"
        exit 1
    }

    $installDir = if ($env:NVE_INSTALL_DIR) { $env:NVE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Novium\bin' }
    $binName = 'nve.exe'

    Write-Host "==> Building release binary ($binName)..."
    & cargo build --release --locked -p novium-virt-cli
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

    $src = Join-Path $repoRoot "target\release\$binName"
    if (-not (Test-Path $src)) { throw "expected binary not found at $src" }

    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    Copy-Item -LiteralPath $src -Destination (Join-Path $installDir $binName) -Force
    Write-Host "==> Installed $binName to $installDir"

    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ($userPath -split ';' -contains $installDir) {
        Write-Host "==> $installDir is already on your user PATH."
    } else {
        [Environment]::SetEnvironmentVariable('Path', "$userPath;$installDir", 'User')
        Write-Host "==> Added $installDir to your user PATH."
        Write-Host "==> Restart your terminal (or sign out/in) for PATH changes to take effect."
    }

    $env:Path = "$installDir;$env:Path"
    Write-Host "==> Done. Run '$installDir\$binName --help' to get started."
}
finally {
    Pop-Location
}
