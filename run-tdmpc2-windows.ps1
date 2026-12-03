param(
    [ValidateRange(1, 100000000)]
    [int]$Steps = 3000,
    [ValidateSet('original', 'fixed', 'adaptive')]
    [string]$Mode = 'original',
    [int]$FixedAt1 = 100,
    [int]$FixedAt2 = 200,
    [ValidateRange(1, 1000)]
    [int]$EvalEpisodes = 3,
    [ValidateRange(1, 1000000)]
    [int]$AdaptiveWindow = 100,
    [ValidateRange(0.000001, 1.0)]
    [double]$AdaptiveThreshold = 0.8,
    [ValidateRange(1, 1000000)]
    [int]$AdaptiveBudget = 400,
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$upstream = Join-Path $PSScriptRoot 'humanoid-bench\upstream-windows'
$venv = Join-Path $PSScriptRoot 'humanoid-bench\.venv-tdmpc2-win311'
$python = Join-Path $venv 'Scripts\python.exe'
$trainer = Join-Path $upstream 'tdmpc2\tdmpc2\train.py'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

if (-not (Test-Path -LiteralPath $trainer)) {
    Invoke-Checked git @('clone', '--depth', '1', 'https://github.com/carlosferrazza/humanoid-bench.git', $upstream)
}
$toolsDir = Join-Path $PSScriptRoot 'humanoid-bench\windows-tools'
$env:PIP_CACHE_DIR = Join-Path $toolsDir 'pip-cache'
if (-not (Test-Path -LiteralPath $python)) {
    $uvRoot = Join-Path $toolsDir 'uv'
    $uv = Join-Path $uvRoot 'bin\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        Invoke-Checked py @('-3.12', '-m', 'pip', 'install', '--no-compile', '--target', $uvRoot, 'uv')
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $toolsDir 'python'
    $env:UV_CACHE_DIR = Join-Path $toolsDir 'cache'
    $pattern = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.11.*-windows-x86_64-none\python.exe'
    $basePython = Get-Item -Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if (-not $basePython) {
        & $uv python install --no-bin 3.11
        $basePython = Get-Item -Path $pattern -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $basePython) { throw 'Could not locate project-managed Python 3.11.' }
    Invoke-Checked $basePython @('--version')
    Invoke-Checked $basePython @('-m', 'venv', $venv)
}

# Apply the rendering change to the dedicated upstream copy for Windows.
$source = [IO.File]::ReadAllText($trainer)
$old = 'if sys.platform != "darwin":'
$new = 'if sys.platform.startswith("linux"):'
if ($source.Contains($old)) {
    [IO.File]::WriteAllText($trainer, $source.Replace($old, $new))
} elseif (-not $source.Contains($new)) {
    throw 'Unexpected upstream rendering setup. Review train.py before continuing.'
}

$previousGL = $env:MUJOCO_GL
$previousPythonPath = $env:PYTHONPATH
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
$buildTemp = Join-Path $PSScriptRoot '.venv\tmp'
New-Item -ItemType Directory -Force -Path $buildTemp | Out-Null
$env:TEMP = $buildTemp
$env:TMP = $buildTemp
Push-Location $upstream
try {
    if (-not $SkipInstall) {
    Invoke-Checked $python @('-m', 'pip', 'install', '--no-compile', 'torch==2.3.1+cu121', 'torchvision==0.18.1+cu121', 'torchaudio==2.3.1+cu121', '--index-url', 'https://download.pytorch.org/whl/cu121')
    # Install the dependencies for classic MuJoCo pushing.
    Invoke-Checked $python @(
        '-m', 'pip', 'install', '--no-compile', 'numpy<2', 'jax[cpu]==0.4.28',
        'gymnasium==0.29.1', 'mujoco==3.1.6', 'dm_control==1.0.20',
        'torchrl==0.4.0', 'tensordict==0.4.0', 'hydra-core==1.3.2',
        'termcolor==2.4.0', 'pandas==2.2.2', 'pyquaternion==0.9.9',
        'tqdm==4.66.4', 'rich==13.7.1', 'imageio==2.34.2'
    )
    }
    Invoke-Checked $python @('-m', 'pip', 'check')
    Invoke-Checked $python @('-c', 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))')

    $env:MUJOCO_GL = 'glfw'
    $env:PYTHONPATH = "$upstream;$(Join-Path $upstream 'tdmpc2')"
    Set-Location (Join-Path $upstream 'tdmpc2')
    $checkpoint = (Join-Path $upstream 'data\reach_one_hand').Replace('\', '/')
    $runName = 'windows_' + $Mode + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
    Invoke-Checked $python @(
        '-u', (Join-Path $PSScriptRoot 'train-push-windows.py'), 'hydra/launcher=basic', 'task=humanoid_h1hand-push-v0',
        'policy_type=reach_single', "policy_path=$checkpoint/torch_model.pt",
        "mean_path=$checkpoint/mean.npy", "var_path=$checkpoint/var.npy",
        "steps=$Steps", 'eval_freq=2500', "eval_episodes=$EvalEpisodes", "+push_mode=$Mode", "+fixed_milestones=[$FixedAt1,$FixedAt2]", "+adaptive_window=$AdaptiveWindow", "+adaptive_threshold=$($AdaptiveThreshold.ToString([cultureinfo]::InvariantCulture))",
        "+adaptive_budget=$AdaptiveBudget", "exp_name=$runName",
        'seed=0', 'disable_wandb=true', 'save_video=false'
    )
} finally {
    $env:MUJOCO_GL = $previousGL
    $env:PYTHONPATH = $previousPythonPath
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
    Pop-Location
}