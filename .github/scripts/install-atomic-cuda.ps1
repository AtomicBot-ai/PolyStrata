# Native NVIDIA redistributables provide nvcc and the libraries without a display driver.
param([ValidateSet('12.9.1', '13.0.2')][string]$Version)
$ErrorActionPreference = 'Stop'
$root = Join-Path $env:RUNNER_TEMP "cuda-$Version"
New-Item $root -ItemType Directory -Force | Out-Null
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$digests = @{
    '12.9.1' = '8335301010b0023ee1ff61eb11e2600ca62002d76780de4089011ad77e0c7630'
    '13.0.2' = 'fce66717a81c510ffeb89ecc3e79849ab34af3b80139f750876d9033e31d71c2'
}
function Get-VerifiedFile($Url, $Path, $Digest) {
    curl.exe --fail --silent --show-error --location --retry 3 $Url -o $Path
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash $Path -Algorithm SHA256).Hash -ne $Digest) {
        throw "Failed to verify $Url"
    }
}
$manifest = Join-Path $root 'redistrib.json'
Get-VerifiedFile "$base/redistrib_$Version.json" $manifest $digests[$Version]
$spec = Get-Content $manifest -Raw | ConvertFrom-Json
$packages = @('cuda_cccl','cuda_cudart','cuda_nvcc','cuda_nvrtc','cuda_nvtx','cuda_profiler_api','libcublas')
if ($Version.StartsWith('13.')) { $packages += 'cuda_crt','libnvvm' }
foreach ($name in $packages) {
    $package = $spec.$name.'windows-x86_64'
    $zip = Join-Path $root "$name.zip"
    Get-VerifiedFile "$base/$($package.relative_path)" $zip $package.sha256
    # Strip the package-specific top directory and overlay the common toolkit layout.
    $unpack = Join-Path $env:RUNNER_TEMP "unpack-$name"
    & 7z x -y "-o$unpack" $zip | Out-Null
    if ($LASTEXITCODE) { throw "Cannot unpack $name" }
    $dir = @(Get-ChildItem $unpack -Directory)
    if ($dir.Count -ne 1) { throw "Unexpected archive layout for $name" }
    Copy-Item "$($dir[0].FullName)/*" $root -Recurse -Force
    Remove-Item $unpack -Recurse -Force
    Remove-Item $zip
}
"CUDA_PATH=$root" >> $env:GITHUB_ENV
$majorMinor = ($Version.Split('.')[0..1] -join '_')
"CUDA_PATH_V${majorMinor}=$root" >> $env:GITHUB_ENV
"$root/bin" >> $env:GITHUB_PATH
