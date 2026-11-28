# Build main.pdf: pdflatex -> bibtex -> pdflatex x2  (MiKTeX or TeX Live on PATH)
param([string]$TexBin = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$pdflatex = if (Test-Path "$TexBin\pdflatex.exe") { "$TexBin\pdflatex.exe" } else { "pdflatex" }
$bibtex   = if (Test-Path "$TexBin\bibtex.exe")   { "$TexBin\bibtex.exe" }   else { "bibtex" }
& $pdflatex -interaction=nonstopmode -halt-on-error main.tex 2>$null | Out-Null
& $bibtex main 2>$null | Out-Null
& $pdflatex -interaction=nonstopmode -halt-on-error main.tex 2>$null | Out-Null
& $pdflatex -interaction=nonstopmode -halt-on-error main.tex 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { throw "pdflatex failed - see main.log" }
Select-String -Path main.log -Pattern '^!|Overfull|undefined' | ForEach-Object { $_.Line }
Remove-Item main.aux, main.bbl, main.blg, main.out -ErrorAction SilentlyContinue
Write-Host "OK -> $PSScriptRoot\main.pdf"
