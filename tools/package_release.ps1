#requires -Version 7.0
# Prepare and verify the four public downloads without any network or publication step.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$WindowsDirectory,
    [Parameter(Mandatory)][string]$LinuxArchive,
    [Parameter(Mandatory)][string]$NotesDirectory,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$Tag
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot 'set_version.ps1') -Check -Tag $Tag
$revision = git -C $root rev-parse --verify HEAD
if ($LASTEXITCODE) { throw 'Cannot identify the release commit.' }

$programs = 'FractalShark', 'FractalSharkCli', 'HpSharkFloatTest', 'FractalSharkTest'
$summary = (Get-Content -LiteralPath (Join-Path $NotesDirectory "FractalShark-$Tag.summary.txt") -Raw).Trim()
if (!$summary) { throw 'The manual did not provide a release summary.' }
$linuxFiles = @(tar -tzf $LinuxArchive)
if ($LASTEXITCODE -or $linuxFiles.Count -ne $programs.Count -or
    (Compare-Object $programs $linuxFiles -CaseSensitive)) {
    throw 'Unexpected Linux archive contents.'
}

# Start with a fresh directory. Never select the first similarly named executable from a build tree.
$out = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$windowsName = "FractalShark-$Tag.zip"
$linuxName = "FractalShark-Linux-$Tag.tar.gz"
$manual = 'FractalShark.pdf'
$zip = Join-Path $out $windowsName
Copy-Item -LiteralPath $LinuxArchive -Destination (Join-Path $out $linuxName)
Copy-Item -LiteralPath (Join-Path $NotesDirectory $manual) -Destination $out

$files = @(
    foreach ($program in $programs) {
        Join-Path $WindowsDirectory "$program.exe"
        Join-Path $WindowsDirectory "$program.pdb"
    }
    Join-Path $out $manual
)
foreach ($path in $files) {
    if (!(Get-Item -LiteralPath $path).Length) { throw "Empty release file $path" }
}
Compress-Archive -LiteralPath $files -DestinationPath $zip

# Check the actual ZIP bytes and version resources. Only the CLI is executed.
$verify = Join-Path $out '_verify'
Expand-Archive -LiteralPath $zip -DestinationPath $verify
if (@(Get-ChildItem -LiteralPath $verify -Force).Count -ne $files.Count) {
    throw 'Unexpected Windows archive contents.'
}
foreach ($path in $files) {
    $copy = Join-Path $verify (Split-Path -Leaf $path)
    if ((Get-FileHash -LiteralPath $path).Hash -cne (Get-FileHash -LiteralPath $copy).Hash) {
        throw "ZIP verification failed for $path"
    }
}
foreach ($program in $programs) {
    $info = (Get-Item -LiteralPath (Join-Path $verify "$program.exe")).VersionInfo
    if ($info.IsDebug -or $info.OriginalFilename -cne "$program.exe" -or
        $info.ProductName -cne 'FractalShark' -or $info.Comments -cne $revision -or
        $info.ProductVersion -cne $Tag -or $info.FileVersion -cne $Tag -or
        $info.ProductVersionRaw.ToString() -cne "$Tag.0.0" -or $info.FileVersionRaw.ToString() -cne "$Tag.0.0") {
        throw "Incorrect version, commit or build configuration for $program.exe"
    }
}
$reported = & (Join-Path $verify 'FractalSharkCli.exe') --version
if ($LASTEXITCODE -or "$reported" -cne "FractalSharkCli $Tag") {
    throw 'Packaged CLI does not match the release tag.'
}

# Use LF and no BOM so sha256sum -c works directly on Linux.
$checksums = foreach ($name in $windowsName, $linuxName, $manual) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $out $name) -Algorithm SHA256).Hash
    $hash.ToLowerInvariant() + '  ' + $name
}
[IO.File]::WriteAllText((Join-Path $out 'SHA256SUMS'), ($checksums -join [char]10) + [char]10)

# Pin links to this tag so the description remains correct when the latest release changes.
$repository = if ($env:GITHUB_REPOSITORY) { $env:GITHUB_REPOSITORY } else { 'mattsaccount364/FractalShark' }
$base = "https://github.com/$repository/releases/download/$Tag"
@"
$summary

### Downloads

- [Windows x64 (ZIP)]($base/$windowsName)
- [Linux x64 (tar.gz)]($base/$linuxName)
- [FractalShark manual (PDF)]($base/$manual) — see Appendix C for detailed release notes.
- [SHA-256 checksums]($base/SHA256SUMS)
"@ | Set-Content -LiteralPath (Join-Path $out 'release.md') -Encoding utf8NoBOM
