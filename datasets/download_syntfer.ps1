# Download SyntFER (Azmoudeh et al., arXiv 2605.17483; github.com/AliAZ98/SyntFER) and unpack it to datasets\SyntFER\images.
# The curated sets are in the authors' Google Drive folder; datasets_224x224.zip holds fineface, finefaceV2, GANmut-F,
# GANmut-V and "Stable Diffusion", each with one folder per emotion (angry, disgusted, fearful, happy, neutral, sad,
# surprised). Needs gdown (pip install gdown); it is run as "python -m gdown" because some Windows setups block
# the gdown.exe launcher.
#   powershell -ExecutionPolicy Bypass -File datasets\download_syntfer.ps1
param([string]$Dest = "$PSScriptRoot\SyntFER", [string]$Python = "python")
New-Item -ItemType Directory -Force $Dest | Out-Null
& $Python -m gdown --folder "https://drive.google.com/drive/folders/1L1HW3rY7l398RMKeZp4e9eV-uZqvoS_j" -O $Dest
$zip = Get-ChildItem $Dest -Recurse -Filter "datasets_224x224.zip" | Select-Object -First 1
if (-not $zip) { throw "datasets_224x224.zip not found under $Dest (the Drive folder may have changed)" }
New-Item -ItemType Directory -Force "$Dest\images" | Out-Null
tar.exe -xf $zip.FullName -C "$Dest\images"
"{0} images" -f (Get-ChildItem "$Dest\images" -Recurse -File).Count
