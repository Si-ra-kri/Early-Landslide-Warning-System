<# Run the cached, no-download NER-LAMP React frontend from PowerShell. #>
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot 'frontend')
npm run dev