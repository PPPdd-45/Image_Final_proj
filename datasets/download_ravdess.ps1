# Download the RAVDESS speech videos (Livingstone & Russo 2018, PLoS ONE; CC BY-NC-SA 4.0, zenodo.org/records/1188976)
# to datasets\RAVDESS\Actor_XX\ and keep only the video-only files (modality 02, vocal channel 01 = speech). Each actor
# zip also holds the same clips with audio (modality 01), which are dropped to halve the disk use (~6.3 GB kept).
# Downloads 6 zips at a time and resumes partial files; re-running skips actors that are already extracted.
#   powershell -ExecutionPolicy Bypass -File datasets\download_ravdess.ps1
param([string]$Dest = "$PSScriptRoot\RAVDESS", [int]$Parallel = 6)
New-Item -ItemType Directory -Force $Dest | Out-Null
$todo = @(1..24 | % { "{0:D2}" -f $_ } | ? { (Get-ChildItem "$Dest\Actor_$_\02-01-*.mp4" -ErrorAction SilentlyContinue).Count -ne 60 })
"to download: $($todo -join ' ')"
for ($s = 0; $s -lt $todo.Count; $s += $Parallel) {
    $batch = $todo[$s..([Math]::Min($s + $Parallel, $todo.Count) - 1)]
    $procs = foreach ($a in $batch) {  # one curl per file (Zenodo is ~0.5 MB/s per connection)
        Start-Process curl.exe -NoNewWindow -PassThru -ArgumentList @(
            "-sS", "-L", "--retry", "5", "-C", "-", "-o", (Join-Path $Dest "Video_Speech_Actor_$a.zip"),
            "https://zenodo.org/records/1188976/files/Video_Speech_Actor_$a.zip?download=1")
    }
    $procs | Wait-Process
    foreach ($a in $batch) {
        $zip = Join-Path $Dest "Video_Speech_Actor_$a.zip"
        tar.exe -xf $zip -C $Dest "Actor_$a/02-01-*"
        $n = (Get-ChildItem "$Dest\Actor_$a\02-01-*.mp4" -ErrorAction SilentlyContinue).Count
        if ($n -eq 60) { Remove-Item $zip }
        "Actor_$a $n clips"
    }
}
