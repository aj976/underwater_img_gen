param(
    [string]$EngineRoot = 'D:\UnrealTurtle\Engine',
    [switch]$Pilot,
    [switch]$MultipleScattering
)

$ErrorActionPreference = 'Stop'
if ($MultipleScattering -and -not $Pilot) {
    throw 'Use -Pilot with -MultipleScattering for the four saved cases.'
}
$editor = Join-Path $EngineRoot 'Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
if (-not (Test-Path -LiteralPath $editor -PathType Leaf)) {
    throw "Unreal Editor was not found at $editor. Pass the installed engine directory through -EngineRoot."
}
$project = Join-Path $PSScriptRoot 'TurtleOptics.uproject'
$script = Join-Path $PSScriptRoot 'render_in_editor.py'
$previousPilot = $env:TURTLE_OPTICS_PILOT
$previousMultiple = $env:TURTLE_OPTICS_MULTIPLE
try {
    $env:TURTLE_OPTICS_PILOT = if ($Pilot) { '1' } else { '0' }
    $env:TURTLE_OPTICS_MULTIPLE = if ($MultipleScattering) { '1' } else { '0' }
    & $editor $project "-ExecutePythonScript=$script" -AllowCommandletRendering -D3D11 -NoSplash -Unattended -stdout -FullStdOutLogOutput
    if ($LASTEXITCODE -ne 0) {
        throw "Unreal Editor exited with code $LASTEXITCODE. See the project log in Saved\Logs."
    }
} finally {
    $env:TURTLE_OPTICS_PILOT = $previousPilot
    $env:TURTLE_OPTICS_MULTIPLE = $previousMultiple
}
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'matched_water_draws.json') -Raw | ConvertFrom-Json
$resultDirectory = if ($MultipleScattering) { 'pilot_multiple_results' } elseif ($Pilot) { 'pilot_results' } else { 'results' }
$results = Join-Path $PSScriptRoot $resultDirectory
foreach ($depth in $manifest.depths_m) {
    foreach ($draw in $manifest.draws) {
        if ($Pilot -and $draw.draw -ne 0) { continue }
        $name = 'Type_{0}_{1:D2}m_draw{2}.rgb32' -f $draw.type, [int]$depth, $draw.draw
        $file = Get-Item -LiteralPath (Join-Path $results $name)
        if ($file.Length -ne ($manifest.width * $manifest.height * 3 * 4)) {
            throw "Unexpected RGB buffer size in $name."
        }
    }
}
