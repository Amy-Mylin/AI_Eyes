# 在项目根目录运行。第三方源码、模型与双目像素临时包均放在本机临时目录。
param([switch]$WithReviv)
$ErrorActionPreference='Stop'
$cache=Join-Path $env:TEMP 'ai_eyes_vision_20261214'
$src=Join-Path $cache 'libsrc/libviso2-master/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
function Install-LocalReplayPackage([string]$dir,[string[]]$pkgs) {
    py -3.11 -m pip install --no-deps --no-compile -i https://pypi.org/simple --target "$cache/$dir" @pkgs
    if ($LASTEXITCODE) { throw "安装 $dir 失败" }
}
function Get-ResearchSource([string]$name,[string]$url,[string]$sum,[string]$folder) {
    $zip=Join-Path $cache $name
    if (!(Test-Path -LiteralPath $zip)) { Invoke-WebRequest -Uri $url -OutFile $zip }
    if ((Get-FileHash -LiteralPath $zip).Hash -ne $sum) { throw "$name 源码校验失败，请核对版本" }
    if (!(Test-Path -LiteralPath "$cache/$folder")) {
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zip,"$cache/$folder")
    }
}
if (!(Test-Path -LiteralPath "$cache/tool/ziglang/zig.exe")) {Install-LocalReplayPackage tool @('ziglang==0.13.0')}
if (!(Test-Path -LiteralPath "$cache/opencv/cv2")) {Install-LocalReplayPackage opencv @('opencv-contrib-python-headless==4.12.0.88')}
Get-ResearchSource url0 'https://codeload.github.com/christian-rauch/libviso2/zip/refs/heads/master' '4A2E10711DFAEBDA3402E8B4A127A38040CB041F101970FD6AE7D96727FBFA03' libsrc
& "$cache/tool/ziglang/zig.exe" c++ -std=c++14 -O3 -DNDEBUG -shared -I "$src" "$PSScriptRoot/bridge.cpp" "$src/viso.cpp" "$src/viso_stereo.cpp" "$src/matcher.cpp" "$src/filter.cpp" "$src/matrix.cpp" "$src/triangle.cpp" -o "$cache/vo.dll"
if ($LASTEXITCODE) { throw '双目库编译失败' }
if ($WithReviv) {
    Get-ResearchSource rev0 'https://codeload.github.com/lvsean/reviv4d/zip/refs/heads/main' 'D6C06FA015CD079E8F67A697EEB84F137FECC01285A9AEB0C44D056522BBEE59' revsrc
    if (!(Test-Path -LiteralPath "$cache/revdeps/win32_setctime")) {
        Install-LocalReplayPackage revdeps ('timm==1.0.22 transformers==4.46.3 tokenizers==0.20.3 diffusers==0.20.0 safetensors huggingface_hub==0.25.2 einops webdataset braceexpand boto3 botocore s3transfer jmespath regex ftfy smplx decord torchmetrics lightning-utilities yacs mediapy loguru ffprobe-python albumentations==1.3.1 qudida scikit-learn==1.6.1 scikit-image==0.25.2 imageio tifffile lazy-loader joblib threadpoolctl wcwidth win32-setctime cloudpickle'.Split(' '))
    }
    py -3.11 -B "$PSScriptRoot/get_reviv.py"
    if ($LASTEXITCODE) {throw 'ReViV 模型下载或校验失败'}
}

