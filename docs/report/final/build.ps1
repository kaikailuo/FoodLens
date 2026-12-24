param([switch]$Publish)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '../../../scripts/tex-tools.ps1')
$xelatex = Get-FoodLensTexTool 'xelatex'
$build = Join-Path $PSScriptRoot 'build'

Push-Location -LiteralPath (Join-Path $PSScriptRoot 'XeLaTeX')
try {
    & python -X utf8 sync_md.py
    if ($LASTEXITCODE -ne 0) { throw 'Failed to convert FoodLens.md' }
    foreach ($pass in 1, 2) {
        & $xelatex '-halt-on-error' '-interaction=nonstopmode' '-output-directory=../build' '-jobname=FoodLens' 'main.tex'
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass $pass failed. See $build/FoodLens.log" }
    }
    $pdf = Join-Path $build 'FoodLens.pdf'
    if ($Publish) {
        Copy-Item -LiteralPath $pdf -Destination (Join-Path $PSScriptRoot 'FoodLens.pdf')
    }
    Write-Output "Built $pdf"
} finally {
    Pop-Location
}
