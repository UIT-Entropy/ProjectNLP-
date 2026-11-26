# Dot-source from PowerShell: . .\scripts\env.ps1
$projectSourcePath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\src'))
if (-not (Test-Path -LiteralPath $projectSourcePath -PathType Container)) {
    throw "Missing source directory: $projectSourcePath"
}
$existingSourcePaths = @($env:PYTHONPATH -split [IO.Path]::PathSeparator | Where-Object { $_ -and $_ -ne $projectSourcePath })
$env:PYTHONPATH = (@($projectSourcePath) + $existingSourcePaths) -join [IO.Path]::PathSeparator
