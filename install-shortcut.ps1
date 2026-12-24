# Adds "Model Tuner" to the Start Menu (pythonw, so no console window). -Desktop adds a desktop icon too.
# -Remove takes them away again.
param([switch]$Desktop, [switch]$Remove)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Venv = if ($env:VENV) { $env:VENV } else { "$env:USERPROFILE\.venvs\model-tuner" }
$Pyw = Join-Path $Venv 'Scripts\pythonw.exe'
$Places = @([Environment]::GetFolderPath('Programs'))
if ($Desktop) { $Places += [Environment]::GetFolderPath('Desktop') }

foreach ($dir in $Places) {
    $lnk = Join-Path $dir 'Model Tuner.lnk'
    if ($Remove) { if (Test-Path $lnk) { Remove-Item $lnk; "removed $lnk" }; continue }
    if (-not (Test-Path $Pyw)) { throw "$Pyw not found; run setup.ps1 first" }
    $sc = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $sc.TargetPath = $Pyw
    $sc.Arguments = '"' + (Join-Path $Root 'gui.pyw') + '"'
    $sc.WorkingDirectory = $Root
    $sc.IconLocation = (Join-Path $Root 'assets\model-tuner.ico') + ',0'
    $sc.Description = 'Fine-tune a local model from a one-line instruction'
    $sc.Save()
    "created $lnk"
}
