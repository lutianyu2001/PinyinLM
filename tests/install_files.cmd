<# : the lines down to the closing mark are cmd's; the rest is PowerShell
@echo off
rem plugin\install.cmd's work on files, on Windows, without an engine, in a scratch user directory: it finds the
rem user directory, refuses to choose among several schemas without a console, installs for the schema `--schema`
rem names by id or by file and makes it the selected one, keeps a patch file and a user.yaml with CRLF line ends
rem byte for byte through an installation and `--uninstall`, changes nothing on a second run, leaves no model behind
rem when another one is installed, takes `--model default` and `12x512` for the repository's models, adds a schema not
rem in use to the list of schemas (through a patch, or into the list the user's patch sets) and takes it out again,
rem refuses a patch file that already sets one of its settings, warns when Rime's library has no librime-lua, and
rem writes its messages in Chinese or English.
rem usage: tests\install_files.cmd
setlocal
set "PINYINLM_TEST=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ([scriptblock]::Create([IO.File]::ReadAllText($env:PINYINLM_TEST, [Text.Encoding]::UTF8)))"
exit /b %errorlevel%
#>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $env:PINYINLM_TEST)
$I = Join-Path $root 'plugin\install.cmd'
$T = Join-Path ([IO.Path]::GetTempPath()) ('pinyinlm-test-' + [Guid]::NewGuid().ToString('N'))
$U = Join-Path $T 'Roaming\Rime'
$before = Join-Path $T 'before'
$utf8 = New-Object Text.UTF8Encoding $false
$oem = [Text.Encoding]::GetEncoding([Console]::OutputEncoding.CodePage)
$chinese = @(936, 65001) -contains $oem.CodePage # whether this console's code page carries the Chinese messages
$script:bad = 0
function Fail([string]$m) { [Console]::Out.WriteLine("FAIL: $m"); $script:bad = 1 }
function Put([string]$p, [string]$t) { [IO.File]::WriteAllBytes($p, $utf8.GetBytes($t)) }
function Get([string]$p) { $utf8.GetString([IO.File]::ReadAllBytes($p)) }
function Snapshot([string]$d) { # every directory under it, and every file with its bytes
  $h = @{}
  foreach ($f in (Get-ChildItem -LiteralPath $d -Recurse -Directory -Force)) { $h[$f.FullName.Substring($d.Length)] = 'directory' }
  foreach ($f in (Get-ChildItem -LiteralPath $d -Recurse -File -Force)) {
    $h[$f.FullName.Substring($d.Length)] = [Convert]::ToBase64String([IO.File]::ReadAllBytes($f.FullName))
  }
  $h
}
function Same([string]$a, [string]$b) {
  $x = Snapshot $a; $y = Snapshot $b
  if ($x.Count -ne $y.Count) { return $false }
  foreach ($k in $x.Keys) { if ($x[$k] -cne $y[$k]) { return $false } }
  $true
}
function Keep { if (Test-Path -LiteralPath $before) { Remove-Item -LiteralPath $before -Recurse -Force }; Copy-Item -LiteralPath $U -Destination $before -Recurse }
function Setup([string]$last) { # a user directory with three schemas, `$last` selected, files with CRLF line ends
  if (Test-Path -LiteralPath $U) { Remove-Item -LiteralPath $U -Recurse -Force }
  New-Item -ItemType Directory -Force -Path $U | Out-Null
  Put "$U\default.yaml" "schema_list:`r`n  - schema: wubi86`r`n  - schema: double_pinyin  # x`r`n  - schema: rime_ice`r`n"
  Put "$U\rime_ice.schema.yaml" "schema:`r`n  schema_id: rime_ice`r`n  name: 雾凇拼音`r`npin_cand_filter:`r`n  - x`r`n"
  Put "$U\double_pinyin.schema.yaml" "schema:`r`n  schema_id: double_pinyin`r`n  name: 自然码双拼`r`n"
  Put "$U\wubi86.schema.yaml" "schema:`r`n  schema_id: wubi86`r`n  name: `"五笔86`"`r`n"
  Put "$U\user.yaml" "var:`r`n  previously_selected_schema: $last`r`n  x: 1`r`n"
  Put "$U\rime_ice.custom.yaml" "patch:`r`n  menu/page_size: 7`r`n"
  Keep
}
# runs install.cmd without a console to ask on; its output goes into `$script:out`, its exit status is returned
function Run {
  $line = 'call "' + $I + '"'
  foreach ($a in $args) { $line += ' "' + $a + '"' }
  [IO.File]::WriteAllText("$T\run.cmd", "@echo off`r`n$line < nul > `"$T\out`" 2>&1`r`nexit /b %errorlevel%`r`n", $oem)
  & cmd.exe /d /c "$T\run.cmd"
  $status = $LASTEXITCODE
  $script:out = $oem.GetString([IO.File]::ReadAllBytes("$T\out"))
  $status
}
function Models { @(Get-ChildItem -LiteralPath $U -Filter '*.safetensors' -File | ForEach-Object { $_.Name }) }

try {
  New-Item -ItemType Directory -Force -Path "$T\models", "$T\shared" | Out-Null
  Put "$T\models\a.safetensors" 'model'; Put "$T\models\b.safetensors" 'model'
  $env:RIME_SHARED_DATA = "$T\shared"
  $small = @('--model', "$T\models\a.safetensors")
  # the directory is found through `%APPDATA%`, unless Weasel is set to use another one
  $env:APPDATA = "$T\Roaming"
  $where = @()
  if ((Get-ItemProperty -Path 'HKCU:\Software\Rime\Weasel' -Name RimeUserDir -ErrorAction SilentlyContinue).RimeUserDir) { $where = @('--user-dir', $U) }

  Setup 'wubi86'
  if ((Run @small @where) -eq 0) { Fail 'chose among several schemas without a console' }
  if ($out -notmatch '--schema') { Fail "no word of ``--schema``: $out" }
  if (-not (Same $before $U)) { Fail 'a run without `--schema` changed the directory' }
  if ((Run @small @where --lang en --schema "$U\rime_ice.schema.yaml") -ne 0) { Fail "install: $out" }
  foreach ($f in 'lua\sentence_maker.lua', 'lua\charmodel.lua', 'lua\charmodel_jit.lua', 'a.safetensors', 'pinyinlm.installed') {
    if (-not (Test-Path -LiteralPath "$U\$f")) { Fail "no $f" }
  }
  $p = Get "$U\rime_ice.custom.yaml"
  if ($p -notmatch 'menu/page_size: 7' -or $p -notmatch '(?m)^  sentence_maker/model: a\.safetensors$' -or $p -notmatch '(?m)^  pin_cand_filter: \[\]$') {
    Fail 'the patch file of the schema named by its file'
  }
  if ((Get "$U\user.yaml") -cne "var:`r`n  previously_selected_schema: rime_ice`r`n  x: 1`r`n") { Fail 'rime_ice is not the selected schema' }
  if ($out -notmatch 'Switched to rime_ice') { Fail "the English messages: $out" }
  if ((Run @small @where --schema rime_ice) -ne 0 -or (Get "$U\rime_ice.custom.yaml") -cne $p) { Fail 'a second run changed the patch file' }
  $null = Run @where --model "$T\models\b.safetensors" --schema rime_ice
  if ((Models) -join ' ' -cne 'b.safetensors') { Fail "another model left $(Models)" }
  foreach ($m in 'default', '12x512') {
    if ((Run @where --model $m --schema rime_ice) -ne 0) { Fail "``--model ${m}``: $out" }
    if ((Models).Count -ne 1 -or (Models) -contains 'b.safetensors') { Fail "``--model $m`` left $(Models)" }
  }
  if ((Models) -notcontains 'pinyinlm-12x512.safetensors') { Fail "``--model 12x512`` installed $(Models)" }
  $null = Run @where --uninstall
  if (-not (Same $before $U)) { Fail '`--uninstall` left the directory changed' }

  Setup 'rime_ice'
  if ((Run @small @where --lang zh --schema rime_ice) -ne 0) { Fail "install with Chinese messages: $out" }
  if ($chinese) {
    if (-not $out.Contains('已把 PinyinLM 装到方案 rime_ice（雾凇拼音）')) { Fail "the Chinese messages: $out" }
    if ($out.Contains('已切换')) { Fail 'switched although rime_ice was selected' }
  }
  $null = Run @where --uninstall
  if (-not (Same $before $U)) { Fail '`--uninstall` after a Chinese run left the directory changed' }

  foreach ($d in $null, "patch:`r`n  menu/page_size: 5`r`n", "patch:`r`n  schema_list:`r`n    - schema: wubi86`r`n    - schema: rime_ice`r`n  x: 1`r`n") {
    Setup 'rime_ice'
    Put "$U\luna_pinyin.schema.yaml" "schema:`r`n  schema_id: luna_pinyin`r`n  name: 朙月拼音`r`n"
    if ($null -ne $d) { Put "$U\default.custom.yaml" $d }
    Keep
    if ((Run @small @where --lang en --schema luna_pinyin) -ne 0) { Fail "install into a schema not in use: $out" }
    $c = Get "$U\default.custom.yaml"
    if ($c -notmatch '- schema: luna_pinyin' -or $out -notmatch 'Added luna_pinyin') { Fail 'luna_pinyin was not added to the list' }
    if ((Get "$U\user.yaml") -notmatch '(?m)^  previously_selected_schema: luna_pinyin') { Fail 'luna_pinyin is not the selected schema' }
    $null = Run @small @where --schema luna_pinyin
    if ((Get "$U\default.custom.yaml") -cne $c) { Fail 'a second run changed default.custom.yaml' }
    $null = Run @where --uninstall
    if (-not (Same $before $U)) { Fail '`--uninstall` after adding a schema left the directory changed' }
  }

  Setup 'rime_ice'
  Put "$U\rime_ice.custom.yaml" "patch:`r`n  sentence_maker/model: other`r`n"
  Keep
  if ((Run @small @where --schema rime_ice) -eq 0) { Fail 'a patch file that sets the model was accepted' }
  if (-not (Same $before $U)) { Fail 'a refused run changed the directory' }

  Setup 'rime_ice'
  New-Item -ItemType Directory -Force -Path "$T\lib" | Out-Null
  $env:RIME_LIB_DIR = "$T\lib"
  foreach ($c in @('', $false), @('Rime', $true), @('.?AVLuaTranslator@rime@@', $false)) {
    if ($c[0] -ne '') { Put "$T\lib\rime.dll" ("`0" + $c[0] + "`0") }
    if ((Run @small @where --lang en --schema rime_ice) -ne 0) { Fail "install: $out" }
    if (($out -match 'no librime-lua') -ne $c[1]) { Fail "the warning on librime-lua, rime.dll holding '$($c[0])': $out" }
  }
  $env:RIME_LIB_DIR = ''
}
finally {
  if (Test-Path -LiteralPath $T) { Remove-Item -LiteralPath $T -Recurse -Force }
}
if ($script:bad -eq 0) { [Console]::Out.WriteLine('install_files: ok') }
exit $script:bad
