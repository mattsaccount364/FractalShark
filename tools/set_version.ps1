#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory, ParameterSetName='Set')][string]$Version,
    [Parameter(Mandatory, ParameterSetName='Check')][switch]$Check,
    [Parameter(ParameterSetName='Check')][string]$Tag
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'VERSION.txt'
$readme = Join-Path $root 'README.md'
$existing = [IO.File]::ReadAllText($source)
if ($Check) {
    $Version = $existing.Trim()
}

# Preserve the spelling of tags such as 0.55 and 0.551. Each field also has to fit in a WORD.
if ($Version -cnotmatch '\A(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})\z' -or
    [int]$Matches[1] -gt 65535 -or [int]$Matches[2] -gt 65535) {
    throw "Invalid version '$Version'. Use major.minor with each component between 0 and 65535."
}

# Only the marked line tracks the current version. Release history and cache formats are independent.
$text = [IO.File]::ReadAllText($readme)
$pattern = [regex]'(?m)^\*\*Current version [0-9]+\.[0-9]+\*\* <!-- application-version -->(?=\r?$)'
if ($pattern.Matches($text).Count -ne 1) {
    throw 'README.md must contain exactly one application-version line.'
}
$updated = $pattern.Replace($text, "**Current version $Version** <!-- application-version -->")

if ($Check) {
    if ($updated -cne $text) { throw "README.md does not match VERSION.txt ($Version)." }
    if ($PSBoundParameters.ContainsKey('Tag') -and $Tag -cne $Version) {
        throw "Tag '$Tag' does not match VERSION.txt ($Version)."
    }
    Write-Output "Verified FractalShark $Version"
    return
}

if ($existing.Trim() -cne $Version) {
    [IO.File]::WriteAllText($source, $Version + [Environment]::NewLine)
}
if ($updated -cne $text) {
    [IO.File]::WriteAllText($readme, $updated)
}
Write-Output "FractalShark $Version. Add a ReleaseEntry for $Version in Notes/FractalShark-C-DevelopmentHistory.tex."
