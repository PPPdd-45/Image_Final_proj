# Download FER2025 (Hugging Face linkyle910125/FER2025, CC BY-NC 4.0) to datasets\FER2025\ and verify SHA-256.
# 7 tars, one per class (Angry ... Surprise), 9.46 GB in all, kept packed: the scripts read the images straight from
# the tars. Pinned to the dataset commit used for every experiment (d187cd3), with the same checksums as
# fer_finetune/scripts/download_dataset.sh. Downloads 3 tars at a time and resumes partial files; re-running skips
# tars whose checksum is already correct.
#   powershell -ExecutionPolicy Bypass -File datasets\download_fer2025.ps1
#   powershell -ExecutionPolicy Bypass -File datasets\download_fer2025.ps1 -Dest fer_finetune\data\raw   # for fer_finetune/
param([string]$Dest = "$PSScriptRoot\FER2025", [int]$Parallel = 3)
$Base = "https://huggingface.co/datasets/linkyle910125/FER2025/resolve/d187cd32e658b3bf0d1ffebddb97b772043f86a8"
$Sha = [ordered]@{
    "Angry.tar"    = "9f5f43fd993cb9ba1065a02054404784b346427b51f4338770e5d25d413bda61"
    "Disgust.tar"  = "58384ecdab2d1a22f8a64880e01c97d0ad50e89222c74ce1898efca09a657aeb"
    "Fear.tar"     = "aecf418139b4f19b4f9cd7069a804e491b87e19c6fd1e61761a54d9261683b5f"
    "Happy.tar"    = "3bf96c577858dd0e54e884ad595f1ec890f98769075bd40ee7601ad27a1b105b"
    "Neutral.tar"  = "eca095a604daebd05401d622069bdec51a83148184b4538fe3ade6bf4df2a4c0"
    "Sad.tar"      = "a83eba87a7d9558ebd475e7e7bf9792fec642a126fc896c5c3808652a605c983"
    "Surprise.tar" = "dead38930311f9b87b423b107f6df90b512dddf8374ccd365313afcd6435e060"
}
New-Item -ItemType Directory -Force $Dest | Out-Null
foreach ($f in "README.md", "data.json") {
    curl.exe -fsSL -o (Join-Path $Dest $f) "$Base/$f"
}

function Test-Tar($name) {
    $path = Join-Path $Dest $name
    (Test-Path $path) -and (Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -eq $Sha[$name]
}

$todo = @($Sha.Keys | ? { -not (Test-Tar $_) })
"to download: $($todo -join ' ')"
for ($s = 0; $s -lt $todo.Count; $s += $Parallel) {
    $batch = $todo[$s..([Math]::Min($s + $Parallel, $todo.Count) - 1)]
    $procs = foreach ($name in $batch) {
        Start-Process curl.exe -NoNewWindow -PassThru -ArgumentList @(
            "-fsSL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", (Join-Path $Dest $name), "$Base/$name")
    }
    $procs | Wait-Process
}

$bad = @($Sha.Keys | ? { -not (Test-Tar $_) })
foreach ($name in $Sha.Keys) { "{0,-13} {1}" -f $name, $(if ($bad -contains $name) { "FAILED" } else { "OK" }) }
if ($bad.Count) {
    # a corrupt partial file would make the next resume append to bad data: delete it so the next run starts clean
    $bad | % { Remove-Item (Join-Path $Dest $_) -ErrorAction SilentlyContinue }
    Write-Error "checksum failed for: $($bad -join ' ') (deleted; run the script again)"
    exit 1
}
