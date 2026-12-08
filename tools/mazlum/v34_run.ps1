# v34: big arch on 2.1x Slowking data (1,091 episodes, feature v2, side-only).
$ErrorActionPreference = "Continue"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$log = Join-Path $env:TEMP "mazlum_v34.log"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "3"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Step([string]$name) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$stamp] === $name ===" | Tee-Object -FilePath $log -Append
}

Step "train v34 big arch, 181k Slowking rows, feature v2 (25 epochs)"
python -u src/mazlum/train_bc.py --dataset data/mazlum/dataset_v34_v2_slowking.npz `
  --arch big --out data/mazlum/model_v34_v2.npz `
  --epochs 25 --lr 1e-3 --batch-size 64 --arena-every 0 --print-every 1 `
  --save-each data/mazlum/v34_epochs *>&1 | Tee-Object -FilePath $log -Append

foreach ($ep in @(15, 20, 25)) {
    $file = "epoch_$('{0:D3}' -f $ep).npz"
    if (-not (Test-Path "$root\data\mazlum\v34_epochs\$file")) { continue }
    $env:MAZLUM_MODEL = "$root\data\mazlum\v34_epochs\$file"
    Step "v34 $file vs dragapult (300 games, seed 777)"
    python -u tools/arena.py --bot0 bots/mazlum_slowking --bot1 bots/dragapult --games 300 --seed 777 `
      --out "results/v34_ep${ep}_dragapult_300.json" *>&1 |
      Select-String -Pattern "^P0 wins|^P1 wins|^errors" | Tee-Object -FilePath $log -Append
}
Remove-Item Env:\MAZLUM_MODEL -ErrorAction SilentlyContinue
Step "done"
