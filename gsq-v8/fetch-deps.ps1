$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Deps = Join-Path $Root 'local-deps'
New-Item -ItemType Directory -Force $Deps | Out-Null
function Fetch-Pinned($Name, $Url, $Commit) {
    $Dir = Join-Path $Deps $Name
    if (!(Test-Path $Dir)) {
        git clone --filter=blob:none --no-checkout $Url $Dir
        if ($LASTEXITCODE) { throw "Clone failed: $Name" }
        git -C $Dir checkout --detach $Commit
        if ($LASTEXITCODE) { throw "Checkout failed: $Name" }
    } else {
        $Dirty = git -C $Dir status --porcelain
        if ($LASTEXITCODE -or $Dirty) { throw "Dirty dependency: $Dir" }
        git -C $Dir fetch origin $Commit
        if ($LASTEXITCODE) { throw "Fetch failed: $Name" }
        git -C $Dir checkout --detach $Commit
        if ($LASTEXITCODE) { throw "Checkout failed: $Name" }
    }
}
Fetch-Pinned 'llama.cpp' 'https://github.com/ggml-org/llama.cpp.git' '3cf03257f219afbe7334045ff7c6a06ac68c627d'
Fetch-Pinned 'rocWMMA' 'https://github.com/ROCm/rocWMMA.git' '1ab208f49945c38626b79e3f0c284d65ac44a781'
