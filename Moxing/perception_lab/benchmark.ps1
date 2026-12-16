$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.cache\ultralytics'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
foreach ($modelName in @('yolo', 'pidnet')) {
    foreach ($side in @(960, 1280)) {
        foreach ($precision in @('fp32', 'fp16')) {
            $tag = "${modelName}_${side}_${precision}_torch_dev"
            if (Test-Path -LiteralPath "results\$tag\summary.json") { continue }
            & '.\.venv\Scripts\python.exe' -u app\evaluate.py --model $modelName `
                --size $side --precision $precision --split dev `
                *> "results\evidence\$tag.log"
            if ($LASTEXITCODE -ne 0) { throw "真实对照失败: $tag" }
        }
    }
}
