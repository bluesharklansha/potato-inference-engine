#Requires -Version 5.1
<#
.SYNOPSIS
    Potato Inference Engine —— 发布前检查（可重复执行，只读）。

.NOTES
    ★ 本文件必须保存为 **UTF-8 with BOM**（EF BB BF）。
      Windows PowerShell 5.1 读无 BOM 的 .ps1 时按系统 ANSI 代码页（中文机器是 GBK）解码，
      中文注释/字符串会被拆错字节，甚至吃掉引号 -> 直接 "Unexpected token" 语法错误。
      PowerShell 7 两种都能读，但入仓的是 5.1 兼容版本，所以 BOM 不能去掉。
      改完如果发现中文变乱码、脚本报语法错误，先检查 BOM。

.DESCRIPTION
    对一个 clone 做发布前体检，输出 PASS / WARN / FAIL：

      1. 敏感项扫描      真实 token / 私钥 / 局域网 IP / UNC 路径 / 本机用户名 / 个人盘符路径
      2. 必备文件        LICENSE、THIRD_PARTY_NOTICES.md、docs/COMPATIBILITY.md 等
      3. 不该入库的      模型权重、可执行文件、目标文件、超大文件
      4. 悬空引用        文档里指向不存在文件的路径

    只读取 git 已跟踪的文件（git ls-files），因此 build/ 之类的产物不会被误报。
    没有 .git 时退化为遍历目录。

.PARAMETER RepoRoot
    仓库根目录。默认是本脚本上一级目录（scripts/ 的父目录）。

.PARAMETER Strict
    把 WARN 也当作失败（-- 用于正式发布前的门禁）。

.PARAMETER MaxFileKB
    单个文件大小上限（KB），默认 500。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/check_release.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/check_release.ps1 -Strict
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = '',
    [switch]$Strict,
    [int]$MaxFileKB = 500
)

$ErrorActionPreference = 'Stop'

# $PSScriptRoot 在 param() 的默认值里不可用（Windows PowerShell 5.1），在这里补解析。
# 脚本位于 <repo>/scripts/，所以仓库根 = 脚本目录的父目录。
if (-not $RepoRoot) {
    $here = $PSScriptRoot
    if (-not $here) { $here = Split-Path -Parent $MyInvocation.MyCommand.Definition }
    $RepoRoot = Split-Path -Parent $here
}
if (-not $RepoRoot) { throw '无法确定仓库根目录，请用 -RepoRoot 显式指定' }
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch { }

# ---------------------------------------------------------------- 基础设施
$script:fail = 0
$script:warn = 0
$script:pass = 0

function Section([string]$title) {
    Write-Host ''
    Write-Host "=== $title ===" -ForegroundColor Cyan
}
function Pass([string]$msg) {
    $script:pass++
    Write-Host "  [PASS] $msg" -ForegroundColor Green
}
function Fail([string]$msg) {
    $script:fail++
    Write-Host "  [FAIL] $msg" -ForegroundColor Red
}
function Warn([string]$msg) {
    $script:warn++
    Write-Host "  [WARN] $msg" -ForegroundColor Yellow
}

$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
Write-Host "PIE release check"
Write-Host "  repo : $RepoRoot"
Write-Host "  time : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "  mode : $(if ($Strict) { 'strict (WARN 也算失败)' } else { 'normal' })"

# --------------------------------------------- 收集文件清单（只认 git 跟踪的）
$tracked = @()
$useGit = Test-Path (Join-Path $RepoRoot '.git')
if ($useGit) {
    $gitFiles = & git -C $RepoRoot ls-files 2>$null
    if ($LASTEXITCODE -eq 0) {
        $tracked = @($gitFiles | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $RepoRoot $_)) })
        Write-Host "  files: $($tracked.Count)（git ls-files）"
    }
}
if (-not $tracked) {
    $useGit = $false
    $tracked = @(Get-ChildItem -LiteralPath $RepoRoot -Recurse -File -Force |
        Where-Object { $_.FullName -notmatch '\\\.git\\' -and $_.FullName -notmatch '\\build\\' } |
        ForEach-Object { $_.FullName.Substring($RepoRoot.Length + 1).Replace('\', '/') })
    Write-Host "  files: $($tracked.Count)（目录遍历，无 git）"
}

# 文本文件才做内容扫描
$textExt = @('.md', '.txt', '.cpp', '.hpp', '.h', '.cu', '.cuh', '.inc', '.js', '.html', '.css',
             '.cmd', '.bat', '.ps1', '.json', '.yml', '.yaml', '.gitignore', '.cmake', '.in', '')
function IsText([string]$name) {
    $e = [System.IO.Path]::GetExtension($name).ToLowerInvariant()
    return ($textExt -contains $e)
}
function Get-TextLines([string]$rel) {
    $p = Join-Path $RepoRoot $rel
    try { return [System.IO.File]::ReadAllLines($p) } catch { return @() }
}

# ================================================================ 1. 敏感项
Section '1. 敏感项扫描'

# FAIL 级：一旦出现就是泄漏
$fatal = [ordered]@{
    'GitHub token (ghp_/gho_/ghu_/ghs_/ghr_)' = 'gh[pousr]_[A-Za-z0-9]{20,}'
    'GitHub fine-grained PAT'                 = 'github_pat_[A-Za-z0-9_]{20,}'
    'AWS access key id'                       = 'AKIA[0-9A-Z]{16}'
    '私钥块'                                  = '-----BEGIN (?:RSA |OPENSSH |EC |DSA |PGP )?PRIVATE KEY'
    'password= 明文'                          = '(?i)password\s*[=:]\s*["'']?[^\s"'']{3,}'
    '局域网 IP'                               = '\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b'
    'UNC 路径'                                = '\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9$_.-]+'
    '本机用户名（C:\Users\<name>）'           = 'C:\\Users\\[A-Za-z0-9._-]+\\'
}

# WARN 级：绝对路径。分两类，语气不同 ——
#   工具链/SDK 路径是文档里正常的"示例路径"，只需要确认没暴露内网机器名；
#   其它盘符（F:\... 、D:\data\...）才可能是个人目录/数据盘，需要认真确认。
$absRx  = '\b[A-Za-z]:\\[A-Za-z0-9_.]|%ProgramFiles(?:\(x86\))?%'
$toolRx = '(?i)^(?:[A-Za-z]:\\(?:Program Files|VS\b|CUDA\b|Windows Kits)|%ProgramFiles)'

$scanTargets = $tracked | Where-Object { IsText $_ }
$fatalHits = 0
foreach ($label in $fatal.Keys) {
    $rx = $fatal[$label]
    $hits = @()
    foreach ($rel in $scanTargets) {
        $lines = Get-TextLines $rel
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match $rx) {
                # 文档里写的形如 \\nas\... 是占位示例，不是真实网络路径。
                # 命中值里带省略号的按示例处理，避免把文档示例报成泄漏。
                $val = [regex]::Match($lines[$i], $rx).Value
                if ($val -match '\.\.\.') { continue }
                $hits += [pscustomobject]@{ File = $rel; Line = $i + 1; Text = $lines[$i].Trim() }
            }
        }
    }
    if ($hits.Count -gt 0) {
        $fatalHits += $hits.Count
        Fail "$label —— $($hits.Count) 处"
        $hits | Select-Object -First 8 | ForEach-Object {
            $t = $_.Text
            if ($t.Length -gt 100) { $t = $t.Substring(0, 100) + '…' }
            Write-Host "         $($_.File):$($_.Line)  $t" -ForegroundColor DarkGray
        }
        if ($hits.Count -gt 8) { Write-Host "         …还有 $($hits.Count - 8) 处" -ForegroundColor DarkGray }
    } else {
        Pass "$label —— 0 处"
    }
}

$buckets = [ordered]@{
    '工具链 / SDK 绝对路径（示例，确认没暴露内网机器名即可）' = @()
    '其它盘符路径（疑似个人目录 / 数据盘，需认真确认）'       = @()
}
foreach ($rel in $scanTargets) {
    $lines = Get-TextLines $rel
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $absRx) {
            $val = [regex]::Match($lines[$i], $absRx).Value
            # 只看命中点后 40 个字符来分类：$val 本身只有 "D:\V" 这么短，
            # 靠它区分不了 D:\VS\BuildTools 和 D:\data。
            $idx = $lines[$i].IndexOf($val)
            $win = if ($idx -ge 0) { $lines[$i].Substring($idx, [Math]::Min(40, $lines[$i].Length - $idx)) } else { $val }
            $key = if ($win -match $toolRx) {
                '工具链 / SDK 绝对路径（示例，确认没暴露内网机器名即可）'
            } else {
                '其它盘符路径（疑似个人目录 / 数据盘，需认真确认）'
            }
            $buckets[$key] += [pscustomobject]@{ File = $rel; Line = $i + 1; Text = $lines[$i].Trim() }
        }
    }
}

foreach ($label in $buckets.Keys) {
    $hits = $buckets[$label]
    if ($hits.Count -gt 0) {
        Warn "$label —— $($hits.Count) 处"
        $hits | Select-Object -First 6 | ForEach-Object {
            $t = $_.Text
            if ($t.Length -gt 100) { $t = $t.Substring(0, 100) + '…' }
            Write-Host "         $($_.File):$($_.Line)  $t" -ForegroundColor DarkGray
        }
        if ($hits.Count -gt 6) { Write-Host "         …还有 $($hits.Count - 6) 处" -ForegroundColor DarkGray }
    } else {
        Pass "$label —— 0 处"
    }
}

# ================================================================ 2. 必备文件
Section '2. 必备文件'

$required = [ordered]@{
    'LICENSE'                  = 'AGPL-3.0 全文'
    'THIRD_PARTY_NOTICES.md'   = '第三方归属'
    'README.md'                = '项目入口'
    'docs/COMPATIBILITY.md'    = '硬件与工具链兼容性'
    'docs/RELEASE.md'          = '发布流程与已知限制'
    'scripts/check_release.ps1' = '本脚本自身（发布门禁）'
    'cpp/CMakeLists.txt'       = '构建入口'
    '.gitignore'               = '忽略规则'
}
foreach ($rel in $required.Keys) {
    $p = Join-Path $RepoRoot $rel
    if (Test-Path -LiteralPath $p) {
        $size = (Get-Item -LiteralPath $p).Length
        Pass "$rel（$size B）—— $($required[$rel])"
    } else {
        Fail "$rel 缺失 —— $($required[$rel])"
    }
}

# LICENSE 完整性：必须是 AGPL-3.0 原文，不被改动
$lic = Join-Path $RepoRoot 'LICENSE'
if (Test-Path -LiteralPath $lic) {
    $licText = [System.IO.File]::ReadAllText($lic)
    $licLines = ([System.IO.File]::ReadAllLines($lic)).Count
    if ($licText -match 'GNU AFFERO GENERAL PUBLIC LICENSE' -and $licText -match 'Version 3, 19 November 2007') {
        Pass "LICENSE 是 AGPL-3.0 原文（$licLines 行）"
    } else {
        Fail "LICENSE 内容不像 AGPL-3.0 原文（$licLines 行）—— 发布前必须逐字使用官方文本"
    }
}

# ================================================================ 3. 不该入库
Section '3. 不该入库的文件'

$badExt = @('.gguf', '.safetensors', '.bin', '.exe', '.dll', '.obj', '.lib', '.pdb', '.ilk', '.exp',
            '.pt', '.pth', '.onnx', '.zip', '.7z', '.rar')
$badHits = @()
foreach ($rel in $tracked) {
    $e = [System.IO.Path]::GetExtension($rel).ToLowerInvariant()
    if ($badExt -contains $e) { $badHits += $rel }
}
if ($badHits.Count -gt 0) {
    Fail "二进制/权重文件 —— $($badHits.Count) 个"
    $badHits | Select-Object -First 10 | ForEach-Object { Write-Host "         $_" -ForegroundColor DarkGray }
} else {
    Pass "无模型权重 / 可执行 / 目标文件"
}

# 大文件：码本表是源码，允许；其余 >MaxFileKB 需人工确认
$bigHits = @()
foreach ($rel in $tracked) {
    $p = Join-Path $RepoRoot $rel
    try { $len = (Get-Item -LiteralPath $p).Length } catch { continue }
    if ($len -gt ($MaxFileKB * 1024)) {
        $bigHits += [pscustomobject]@{ File = $rel; KB = [int]($len / 1024) }
    }
}
$allowBig = @('.hpp', '.inc', '.cuh', '.h')     # 量化码本是源码，天生大
$bigBad = @($bigHits | Where-Object { $allowBig -notcontains [System.IO.Path]::GetExtension($_.File).ToLowerInvariant() })
if ($bigHits.Count -eq 0) {
    Pass "无 > $MaxFileKB KB 的文件"
} else {
    $bigOk = @($bigHits | Where-Object { $allowBig -contains [System.IO.Path]::GetExtension($_.File).ToLowerInvariant() })
    if ($bigOk.Count -gt 0) {
        Pass "$($bigOk.Count) 个源码码本 > $MaxFileKB KB（允许）：" + (($bigOk | ForEach-Object { "$($_.File) $($_.KB)KB" }) -join ', ')
    }
    if ($bigBad.Count -gt 0) {
        Fail "$($bigBad.Count) 个非源码大文件 > $MaxFileKB KB"
        $bigBad | ForEach-Object { Write-Host "         $($_.File)  $($_.KB) KB" -ForegroundColor DarkGray }
    } else {
        Pass "无非源码大文件"
    }
}

# ================================================================ 4. 悬空引用
Section '4. 文档悬空引用'

$mdFiles = @($tracked | Where-Object { $_ -match '\.md$' })
$refRx = [regex]'`([^`\r\n]+?\.(?:md|cpp|hpp|h|cu|cuh|inc|js|html|css|py|json|cmd|ps1|txt|cmake))`'

# 分类规则（避免把 SDK 头文件 / 上游仓库路径误报成仓库悬空引用）：
#   FAIL  以仓库自身顶层目录开头，且解析不到 —— 这种多半是真断链
#   WARN  通配符（*）、仅文件名且像 SDK 头文件、或上游项目路径（ggml/、inference/、*.py）
$repoTop = @('src', 'include', 'tools', 'docs', 'cpp', 'webui', 'scripts', 'tests')
$sdkExt = @('.h', '.hpp', '.cuh', '.inc')

$dangling = @()
$danglingWarn = @()
foreach ($rel in $mdFiles) {
    $lines = Get-TextLines $rel
    $mdDir = Split-Path -Parent (Join-Path $RepoRoot $rel)
    for ($i = 0; $i -lt $lines.Count; $i++) {
        foreach ($m in $refRx.Matches($lines[$i])) {
            $ref = $m.Groups[1].Value.Trim()
            if ($ref -match '^(https?://|www\.)') { continue }

            # 通配符：无法静态校验，只提示
            if ($ref -match '\*') {
                $danglingWarn += [pscustomobject]@{ File = $rel; Line = $i + 1; Ref = $ref; Why = '通配符引用' }
                continue
            }

            $cand = $ref.Replace('/', '\')
            $cands = @(
                (Join-Path $mdDir $cand),
                (Join-Path $RepoRoot $cand),
                (Join-Path $RepoRoot "cpp\$cand"),
                (Join-Path $RepoRoot "docs\$cand")
            )
            $found = $false
            foreach ($c in $cands) { if (Test-Path -LiteralPath $c) { $found = $true; break } }
            if (-not $found -and $cand -notmatch '\\') {
                # 只写文件名：全仓库同名即算存在
                foreach ($t in $tracked) { if ((Split-Path -Leaf $t) -eq $cand) { $found = $true; break } }
            }
            if ($found) { continue }

            $top = ($ref -split '[\\/]')[0]
            $ext = [System.IO.Path]::GetExtension($ref).ToLowerInvariant()
            $item = [pscustomobject]@{ File = $rel; Line = $i + 1; Ref = $ref; Why = '' }
            if ($repoTop -contains $top) {
                $dangling += $item                                   # 仓库内路径却不存在 -> FAIL
            } elseif ($cand -notmatch '\\' -and $sdkExt -contains $ext) {
                $item.Why = 'SDK/系统头文件'
                $danglingWarn += $item                               # cuda_runtime.h 之类
            } else {
                $item.Why = '上游/外部路径或开发期脚本'
                $danglingWarn += $item
            }
        }
    }
}
if ($dangling.Count -eq 0) {
    Pass "无指向仓库内的悬空引用"
} else {
    Fail "仓库内悬空引用 —— $($dangling.Count) 处"
    $dangling | ForEach-Object {
        Write-Host "         $($_.File):$($_.Line)  ->  $($_.Ref)" -ForegroundColor DarkGray
    }
}
if ($danglingWarn.Count -gt 0) {
    Warn "$($danglingWarn.Count) 处引用无法静态确认（SDK 头文件 / 上游路径 / 通配符），人工过一眼"
    $danglingWarn | ForEach-Object {
        Write-Host "         $($_.File):$($_.Line)  ->  $($_.Ref)（$($_.Why)）" -ForegroundColor DarkGray
    }
}

# ================================================================ 汇总
Section '汇总'
$status = if ($script:fail -gt 0) { 'FAIL' }
          elseif ($Strict -and $script:warn -gt 0) { 'FAIL(strict)' }
          else { 'PASS' }
Write-Host ("  PASS={0}  WARN={1}  FAIL={2}" -f $script:pass, $script:warn, $script:fail)
if ($status -eq 'PASS') {
    Write-Host "  结论：$status -- 可以进入发布流程" -ForegroundColor Green
    exit 0
} else {
    Write-Host "  结论：$status -- 修完再发" -ForegroundColor Red
    exit 1
}
