# Read-only target-machine inventory. Does not install WSL, drivers or Python.
$ErrorActionPreference = 'Continue'
$projectPath = Split-Path -Parent $PSScriptRoot
$recordPath = Join-Path $projectPath 'artifacts\protocol'
New-Item -ItemType Directory -Force -Path $recordPath | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
Start-Transcript -Path (Join-Path $recordPath "windows-machine-$stamp.txt")
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,TotalVisibleMemorySize,FreePhysicalMemory
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
wsl --list --verbose
wsl --status
Stop-Transcript
Write-Output 'Read USB_TRAINING_CHECKLIST.md next. Check the dedicated GPU memory reported by nvidia-smi.'
