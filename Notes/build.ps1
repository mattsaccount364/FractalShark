param([switch]$NoOpen)

$ErrorActionPreference = 'Stop'
if (-not $NoOpen) {
    # Acrobat can hold the output PDF open. Automated checks leave desktop applications alone.
    Get-Process -Name "AcroRd32","Acrobat" -ErrorAction SilentlyContinue | Stop-Process -Force
}

function Invoke-NotesPass {
    pdflatex -interaction=nonstopmode -halt-on-error FractalShark.tex
    if ($LASTEXITCODE -ne 0) { throw "Notes compilation failed. See FractalShark.log." }
}

Invoke-NotesPass
bibtex FractalShark
if ($LASTEXITCODE -ne 0) { throw "Bibliography generation failed. See FractalShark.blg." }
Invoke-NotesPass
Invoke-NotesPass

if (-not $NoOpen) {
    Start-Process .\FractalShark.pdf
}
