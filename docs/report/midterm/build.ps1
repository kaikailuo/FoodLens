$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    . (Join-Path $PSScriptRoot '../../../scripts/tex-tools.ps1')
    $texTools = @{ xelatex = (Get-FoodLensTexTool 'xelatex'); bibtex = (Get-FoodLensTexTool 'bibtex') }
    $buildDirectory = Join-Path $PSScriptRoot 'build/latex'
    New-Item -ItemType Directory -Path $buildDirectory -Force | Out-Null
    foreach ($step in @('xelatex', 'bibtex', 'xelatex', 'xelatex')) {
        if ($step -eq 'bibtex') {
            & ($texTools['bibtex']) 'build/latex/foodlens_midterm'
        } else {
            & ($texTools['xelatex']) -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$buildDirectory" foodlens_midterm.tex
        }
        if ($LASTEXITCODE -ne 0) { throw "$step failed (exit $LASTEXITCODE)" }
    }
    Copy-Item -LiteralPath (Join-Path $buildDirectory 'foodlens_midterm.pdf') -Destination (Join-Path $PSScriptRoot 'foodlens_midterm_v2.pdf') -Force
    Write-Host 'Built foodlens_midterm_v2.pdf; intermediates: build/latex/.'
} finally { Pop-Location }
