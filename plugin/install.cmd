<# : the lines down to the closing mark are cmd's; the rest is PowerShell, which Windows has built in
@echo off
rem Installs PinyinLM into Weasel's Rime user directory on Windows, or takes it out again.
rem usage: plugin\install.cmd [--user-dir <DIR>] [--schema <NAME|FILE>] [--model default|12x512|<FILE>] [--lang en|zh]
rem        plugin\install.cmd --uninstall [--user-dir <DIR>]
rem   --user-dir  the Rime user directory; default: the one Weasel is set to use, else %APPDATA%\Rime
rem   --schema    the schema to add PinyinLM to: its id, or the path of its <NAME>.schema.yaml. Without it: the only
rem               schema in use, or with several the one chosen from the list this script shows (the schemas in use,
rem               then the others it finds), where it recommends the pinyin schema used last, else the first pinyin
rem               one. Without a console to ask on, several schemas need `--schema`.
rem   --model     the model: `default` (the 4x384 model with the n-gram table, also without `--model`), `12x512` (the
rem               12x512 model, for a librime-lua built against LuaJIT), or a model file
rem   --lang      the language of the messages; default: Chinese where the system's language is, else English
rem Copies the plugin's Lua files into <DIR>\lua and the model into <DIR>, adds its settings to
rem <DIR>\<NAME>.custom.yaml between two marker lines, keeping what the file already holds, and makes <NAME> the
rem selected schema (user.yaml), adding it to the schemas in use (default.custom.yaml, between the same marker
rem lines) when it is not among them. Running it again brings an installation up to date. What it did is listed in
rem <DIR>\pinyinlm.installed, which `--uninstall` reads to undo exactly that. Redeploy Rime afterwards.
rem It warns when Weasel has no librime-lua, which the plugin runs on (`RIME_LIB_DIR` names the directory of rime.dll
rem when it is not Weasel's).
rem Files are read and written byte for byte, so their line ends and encoding stay as they are.
setlocal DisableDelayedExpansion
set "PINYINLM_SELF=%~f0"
rem started by a double click, the command line of this cmd holds the script's full path: the window then stays
rem until a key is pressed. The command line is read with delayed expansion, so that nothing in it is run.
setlocal EnableDelayedExpansion
set "PINYINLM_LINE=!cmdcmdline!"
set "PINYINLM_PAUSE="
if not "!PINYINLM_LINE:%~f0=!"=="!PINYINLM_LINE!" set "PINYINLM_PAUSE=1"
endlocal & set "PINYINLM_PAUSE=%PINYINLM_PAUSE%"
rem the arguments follow a comment sign, so PowerShell does not run them; the script reads them from its command line
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ([scriptblock]::Create([IO.File]::ReadAllText($env:PINYINLM_SELF, [Text.Encoding]::UTF8))) #" %*
set "PINYINLM_STATUS=%errorlevel%"
if defined PINYINLM_PAUSE pause
exit /b %PINYINLM_STATUS%
#>
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $env:PINYINLM_SELF
$defaultModel = Join-Path $here '..\models\pinyinlm-4x384-ngram.safetensors'
$bigModel = Join-Path $here '..\models\pinyinlm-12x512.safetensors'
$BEGIN = '  # >>> PinyinLM >>>'
$END = '  # <<< PinyinLM <<<'
$bytes = [Text.Encoding]::GetEncoding(28591) # one character a byte: a file read and written through it keeps every byte
$utf8 = New-Object Text.UTF8Encoding $false

$cl = [Environment]::GetCommandLineArgs()
$at = [Array]::IndexOf($cl, '-Command') + 2
$argv = New-Object Collections.Generic.List[string]
for ($i = $at; $i -lt $cl.Length; $i++) { $argv.Add($cl[$i]) }
$dir = ''; $schema = ''; $model = ''; $uninstall = $false; $lang = ''
function Usage {
  [Console]::Error.WriteLine('usage: plugin\install.cmd [--user-dir <DIR>] [--schema <NAME|FILE>] [--model default|12x512|<FILE>] [--lang en|zh]')
  [Console]::Error.WriteLine('       plugin\install.cmd --uninstall [--user-dir <DIR>]')
  exit 2
}
for ($i = 0; $i -lt $argv.Count; $i++) {
  $a = $argv[$i]
  if ($a -eq '--uninstall') { $uninstall = $true; continue }
  if (@('--user-dir', '--schema', '--model', '--lang') -notcontains $a -or $i + 1 -ge $argv.Count) { Usage }
  $i++
  switch ($a) {
    '--user-dir' { $dir = $argv[$i] }
    '--schema' { $schema = $argv[$i] }
    '--model' { $model = $argv[$i] }
    '--lang' { $lang = $argv[$i] }
  }
}

if ($lang -eq '') { $lang = (Get-UICulture).Name }
$zh = $lang -like 'zh*'
function Say([string]$en, [string]$cn) { if ($zh) { $cn -f $args } else { $en -f $args } } # a format, `{0} {1}`
function Line { [Console]::Out.WriteLine((Say @args)) }
function Die { [Console]::Error.WriteLine((Say @args)); exit 1 }
function Width([string]$s) { # the columns a text takes in a console: CJK and full-width forms take two
  $w = 0
  foreach ($c in $s.ToCharArray()) {
    $n = [int]$c
    if ($n -ge 0xDC00 -and $n -le 0xDFFF) { continue }
    if ($n -ge 0x2E80) { $w += 2 } else { $w += 1 }
  }
  $w
}
function ReadBytes([string]$p) { $bytes.GetString([IO.File]::ReadAllBytes($p)) }
function WriteBytes([string]$p, [string]$s) { [IO.File]::WriteAllBytes($p, $bytes.GetBytes($s)) }
function AsBytes([string]$s) { $bytes.GetString($utf8.GetBytes($s)) }
function AsText([string]$s) { $utf8.GetString($bytes.GetBytes($s)) }
function Records([string]$t) { # a text's lines, each keeping its carriage return
  $r = New-Object Collections.Generic.List[string]
  if ($t -eq '') { return , $r }
  $parts = $t.Split("`n")
  $n = $parts.Length
  if ($t.EndsWith("`n")) { $n-- }
  for ($k = 0; $k -lt $n; $k++) { $r.Add($parts[$k]) }
  , $r
}
function Text($records) { if ($records.Count -eq 0) { '' } else { ($records -join "`n") + "`n" } }
function Without($records) { # the lines outside the marker lines
  $r = New-Object Collections.Generic.List[string]
  $skip = $false
  foreach ($l in $records) {
    if ($l -ceq $BEGIN) { $skip = $true; continue }
    if ($l -ceq $END) { $skip = $false; continue }
    if (-not $skip) { $r.Add($l) }
  }
  , $r
}
function After($records, [string]$pattern, $block) { # the lines with the block put after the first line that matches
  $r = New-Object Collections.Generic.List[string]
  $done = $false
  foreach ($l in $records) {
    $r.Add($l)
    if (-not $done -and $l -cmatch $pattern) { $r.AddRange([string[]]$block); $done = $true }
  }
  , $r
}

if ($dir -eq '') {
  # the directory Weasel is set to use, else its default
  $set = (Get-ItemProperty -Path 'HKCU:\Software\Rime\Weasel' -Name RimeUserDir -ErrorAction SilentlyContinue).RimeUserDir
  if ($set) { $dir = $set } else { $dir = Join-Path $env:APPDATA 'Rime' }
  if (-not (Test-Path -LiteralPath $dir -PathType Container)) {
    Die 'No Rime user directory found. Name it with `--user-dir <DIR>`.' '没找到 Rime 用户目录，请用 `--user-dir <目录>` 指定'
  }
}
if (-not (Test-Path -LiteralPath $dir -PathType Container)) { Die '"{0}" is not a directory' '“{0}”不是目录' $dir }
$dir = (Resolve-Path -LiteralPath $dir).ProviderPath
# Rime's shared data, where the schemas Weasel ships are
$shared = $env:RIME_SHARED_DATA
$lib = $env:RIME_LIB_DIR
foreach ($k in 'HKLM:\SOFTWARE\WOW6432Node\Rime\Weasel', 'HKLM:\SOFTWARE\Rime\Weasel') {
  $root = (Get-ItemProperty -Path $k -Name WeaselRoot -ErrorAction SilentlyContinue).WeaselRoot
  if ($root) {
    if (-not $shared) { $shared = Join-Path $root 'data' }
    if (-not $lib) { $lib = $root }
    break
  }
}
$list = Join-Path $dir 'pinyinlm.installed'
$user = Join-Path $dir 'user.yaml'
$selected = '^\s*previously_selected_schema:\s*'

function SelectedRaw { # the schema that user.yaml names as selected, as written there (`''` when it names none)
  if (-not (Test-Path -LiteralPath $user)) { return '' }
  foreach ($l in (Records (ReadBytes $user))) {
    if ($l -cmatch $selected) { return ($l -creplace $selected, '').TrimEnd("`r") }
  }
  ''
}
function SelectSchema([string]$v) { # writes it where user.yaml already names one, keeping the line's indent and end
  $r = New-Object Collections.Generic.List[string]
  $done = $false
  foreach ($l in (Records (ReadBytes $user))) {
    if (-not $done -and $l -cmatch $selected) {
      $cr = ''
      if ($l.EndsWith("`r")) { $cr = "`r" }
      $l = $Matches[0] + $v + $cr; $done = $true
    }
    $r.Add($l)
  }
  WriteBytes $user (Text $r)
}
function Unpatch([string]$f, [bool]$made) { # takes our settings out of a patch file; removes one this script made
  if (-not (Test-Path -LiteralPath $f)) { return }
  $t = Text (Without (Records (ReadBytes $f)))
  if ($made -and $t.TrimEnd("`n") -ceq 'patch:') { Remove-Item -LiteralPath $f } else { WriteBytes $f $t }
}
function ListLines { if (Test-Path -LiteralPath $list) { [IO.File]::ReadAllText($list, $utf8).Split("`n") } }
function Listed([string]$line) { @(ListLines) -ccontains $line }
function RemoveListed { # undoes what the list names
  if (-not (Test-Path -LiteralPath $list)) { return }
  $lines = @(ListLines)
  foreach ($l in $lines) {
    $f = $l.Split("`t")
    switch ($f[0]) {
      'file' { Remove-Item -LiteralPath (Join-Path $dir $f[1]) -Force -ErrorAction SilentlyContinue }
      'patched' { Unpatch (Join-Path $dir $f[1]) $false }
      'made' { Unpatch (Join-Path $dir $f[1]) $true }
      'selected' { if ((SelectedRaw) -ceq (AsBytes $f[1])) { SelectSchema (AsBytes $f[2]) } }
    }
  }
  $lua = Join-Path $dir 'lua'
  if ($lines -ccontains "madedir`tlua" -and (Test-Path -LiteralPath $lua) -and -not (Get-ChildItem -LiteralPath $lua -Force)) {
    Remove-Item -LiteralPath $lua
  }
  Remove-Item -LiteralPath $list
}

if ($uninstall) {
  if (-not (Test-Path -LiteralPath $list)) { Die 'PinyinLM is not installed in "{0}"' '“{0}”里没有装 PinyinLM' $dir }
  RemoveListed
  Line 'PinyinLM removed from "{0}". Redeploy Rime.' '已从“{0}”卸载 PinyinLM，请重新部署 Rime' $dir
  exit 0
}

function SchemaFile([string]$name) { # the user directory, what the engine built there, the shared data
  $places = @((Join-Path $dir "$name.schema.yaml"), (Join-Path $dir "build\$name.schema.yaml"))
  if ($shared) { $places += (Join-Path $shared "$name.schema.yaml") }
  foreach ($f in $places) { if (Test-Path -LiteralPath $f -PathType Leaf) { return $f } }
  ''
}
function SchemaName([string]$name) { # the name the schema shows, `''` when its file is not found
  $f = SchemaFile $name
  if ($f -eq '') { return '' }
  foreach ($l in (Records (ReadBytes $f))) {
    if ($l -cmatch '^  name:\s*(.*)$') { return (AsText $Matches[1]).Replace('"', '').Replace("'", '').Replace("`r", '') }
  }
  ''
}
function IsPinyin([string]$name) { # a full pinyin schema, as far as its id and name tell
  $t = "$name $(SchemaName $name)"
  if ($t -cmatch 'double_pinyin|双拼|terra_pinyin|地球拼音|radical|拆字') { return $false }
  $t -cmatch 'pinyin|拼音|rime_ice|luna|全拼'
}

$last = (AsText (SelectedRaw)).Replace('"', '').Replace("'", '')
# the schemas in use: the list the engine built, else the user's patch of it, else the default's
$schemas = New-Object Collections.Generic.List[string]
$lists = @((Join-Path $dir 'build\default.yaml'), (Join-Path $dir 'default.custom.yaml'), (Join-Path $dir 'default.yaml'))
if ($shared) { $lists += (Join-Path $shared 'default.yaml') }
foreach ($f in $lists) {
  if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { continue }
  foreach ($l in (Records (ReadBytes $f))) {
    if ($l -cmatch '^\s*-\s*\{?\s*schema:\s*([A-Za-z0-9_.-]*)') { $schemas.Add($Matches[1]) }
  }
  if ($schemas.Count -gt 0) { break }
}
# `--schema` may give the schema's file: its id is the file's name
if ($schema -match '[\\/]|\.schema\.yaml$') { $schema = (Split-Path -Leaf $schema) -replace '\.schema\.yaml$', '' }
if ($schema -eq '') {
  # the other schemas found: a schema file in the user directory or the shared data, not in use
  $others = New-Object Collections.Generic.List[string]
  $places = @($dir)
  if ($shared -and (Test-Path -LiteralPath $shared)) { $places += $shared }
  foreach ($p in $places) {
    foreach ($f in (Get-ChildItem -LiteralPath $p -Filter '*.schema.yaml' -File | Sort-Object Name)) {
      $s = $f.Name -replace '\.schema\.yaml$', ''
      if (-not $schemas.Contains($s) -and -not $others.Contains($s)) { $others.Add($s) }
    }
  }
  if ($schemas.Count + $others.Count -eq 0) {
    Die 'No schema found in "{0}". Name one with `--schema <NAME>`.' '“{0}”里没找到输入方案，请用 `--schema <方案>` 指定' $dir
  }
  $recommended = ''
  if ($last -ne '' -and (IsPinyin $last)) { $recommended = $last }
  else { foreach ($s in @($schemas) + @($others)) { if (IsPinyin $s) { $recommended = $s; break } } }
  if ($schemas.Count -eq 1) { $schema = $schemas[0] }
  elseif (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
    Line ("PinyinLM works with pinyin schemas only.`n" + 'The schemas in "{0}":' + "`n") ("PinyinLM 只能装在拼音方案上。`n" + '“{0}”里的方案：' + "`n") $dir
    # in each group the recommended schema comes first and the one selected now second
    $all = New-Object Collections.Generic.List[string]
    foreach ($group in $schemas, $others) {
      foreach ($s in $group) { if ($s -ceq $recommended) { $all.Add($s) } }
      foreach ($s in $group) { if ($s -ceq $last -and $s -cne $recommended) { $all.Add($s) } }
      foreach ($s in $group) { if ($s -cne $recommended -and $s -cne $last) { $all.Add($s) } }
    }
    # a row: its marks ("*" the recommended one, ">" the one selected now), its number, its id and its name; the marks
    # are explained under the list
    $default = ''; $wide = 0; $wname = 0; $names = @{}
    foreach ($s in $all) {
      if ($s.Length -gt $wide) { $wide = $s.Length }
      $names[$s] = SchemaName $s
      $w = Width $names[$s]
      if ($w -gt $wname) { $wname = $w }
    }
    $rule = '-' * ($wide + $wname + 9)
    for ($n = 0; $n -lt $all.Count; $n++) {
      $s = $all[$n]
      if ($n -eq 0 -and $schemas.Count -gt 0) { Line 'In use' '已启用'; [Console]::Out.WriteLine($rule) }
      if ($n -eq $schemas.Count) {
        if ($n -gt 0) { [Console]::Out.WriteLine() }
        Line 'Not in use' '未启用'; [Console]::Out.WriteLine($rule)
      }
      $mark = ' '
      if ($s -ceq $recommended) { $default = "$($n + 1)"; $mark = '*' }
      if ($s -ceq $last) { $mark += '>' } else { $mark += ' ' }
      [Console]::Out.WriteLine(('{0} {1,2}  {2}  {3}' -f $mark, ($n + 1), $s.PadRight($wide), $names[$s]))
    }
    $legend = @()
    if ($default -ne '') { $legend += (Say '"*": recommended' '"*"：推荐') }
    if ($last -ne '') { $legend += (Say '">": current' '">"：当前') }
    if ($legend.Count -gt 0) { [Console]::Out.WriteLine(); [Console]::Out.WriteLine($legend -join '   ') }
    if ($default -ne '') { [Console]::Out.Write((Say 'Install into which one? Number [{0}]: ' '装到哪个方案？输入编号 [{0}]：' $default)) }
    else { [Console]::Out.Write((Say 'Install into which one? Number: ' '装到哪个方案？输入编号：')) }
    $choice = [Console]::ReadLine()
    if (-not $choice) { $choice = $default }
    if ($choice -notmatch '^[0-9]+$' -or [int]$choice -lt 1 -or [int]$choice -gt $all.Count) { Die 'No such number.' '没有这个编号' }
    $schema = $all[[int]$choice - 1]
  }
  else { Die 'Several schemas in "{0}". Name one with `--schema <NAME>`.' '“{0}”里有多个方案，请用 `--schema <方案>` 指定' $dir }
}
# a schema not in use is added to the list of schemas, also one an earlier run added (its list entry says so)
$enable = ($schemas.Count -gt 0 -and -not $schemas.Contains($schema)) -or (Listed "enabled`t$schema")
if ($model -eq '' -or $model -eq 'default') { $model = $defaultModel } elseif ($model -eq '12x512') { $model = $bigModel }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { Die 'No model file "{0}"' '找不到模型文件“{0}”' $model }
$yaml = "$schema.custom.yaml"
$name = Split-Path -Leaf $model
$patch = '^patch:\s*(#.*)?$'

# what the patch file holds besides an earlier installation's settings must leave room for ours
$rest = New-Object Collections.Generic.List[string]
$target = Join-Path $dir $yaml
if (Test-Path -LiteralPath $target) {
  $rest = Without (Records (ReadBytes $target))
  if (-not ($rest | Where-Object { $_ -cmatch $patch })) {
    Die '"{0}" has no line `patch:`. Add the settings by hand: README, Manually.' '“{0}”里没有 `patch:` 这一行，请照 README 的手动安装一节自己加' $target
  }
  $ours = '^\s+["'']?(engine/translators/@before 0|engine/filters/@next|pin_cand_filter|sentence_maker/model)["'']?\s*:'
  $clash = @($rest | Where-Object { $_ -cmatch $ours })
  if ($clash.Count -gt 0) {
    foreach ($l in $clash) { [Console]::Error.WriteLine((AsText $l).TrimEnd("`r")) }
    Die '"{0}" already has the settings above. Merge them by hand: README, Manually.' '“{0}”里已经有上面这些设置，请照 README 的手动安装一节自己合并' $target
  }
}
# the schema's own file tells whether it pins candidates before the sentence (rime-ice does)
$block = New-Object Collections.Generic.List[string]
$block.Add($BEGIN)
$block.Add('  engine/translators/@before 0: lua_translator@*sentence_maker')
$block.Add('  engine/filters/@next: lua_filter@*sentence_maker*rank')
$sf = SchemaFile $schema
if ($sf -ne '' -and ((Records (ReadBytes $sf)) | Where-Object { $_ -cmatch '^pin_cand_filter:' })) { $block.Add('  pin_cand_filter: []') }
$block.Add('  sentence_maker/model: ' + (AsBytes $name))
$block.Add($END)
# the new patch file is made in full before anything in the directory changes
if ($rest.Count -gt 0) { $new = After $rest $patch $block }
else { $new = New-Object Collections.Generic.List[string]; $new.Add('patch:'); $new.AddRange($block) }

# the list of schemas with this one added: appended through a patch, or put into the list the user's patch sets
$dyaml = 'default.custom.yaml'
$dtarget = Join-Path $dir $dyaml
if ($enable) {
  $entry = "- schema: $schema"
  $drest = New-Object Collections.Generic.List[string]
  if (Test-Path -LiteralPath $dtarget) { $drest = Without (Records (ReadBytes $dtarget)) }
  $dnew = New-Object Collections.Generic.List[string]
  if ($drest.Count -eq 0) {
    $dnew.AddRange([string[]]@('patch:', $BEGIN, '  schema_list/+:', "    $entry", $END))
  }
  elseif ($drest | Where-Object { $_ -cmatch '^  schema_list:\s*(#.*)?$' }) {
    # into the list itself, after its first line, with the indent of the entry that follows
    $hold = $null; $done = $false
    foreach ($l in $drest) {
      if ($null -ne $hold) {
        $pad = '    '
        if ($l -cmatch '^(\s*)-') { $pad = $Matches[1] }
        $dnew.AddRange([string[]]@($hold, $BEGIN, "$pad$entry", $END)); $hold = $null
      }
      if (-not $done -and $l -cmatch '^  schema_list:\s*(#.*)?$') { $hold = $l; $done = $true; continue }
      $dnew.Add($l)
    }
    if ($null -ne $hold) { $dnew.AddRange([string[]]@($hold, $BEGIN, "    $entry", $END)) }
  }
  elseif ($drest | Where-Object { $_ -cmatch $patch }) {
    $dnew = After $drest $patch @($BEGIN, '  schema_list/+:', "    $entry", $END)
  }
  else {
    Die '"{0}" has no line `patch:`. Add {1} to its `schema_list` by hand, or choose a schema in use.' '“{0}”里没有 `patch:` 这一行，请自己把 {1} 加进 `schema_list`，或者选一个已启用的方案' $dtarget $schema
  }
}

function LacksLua { # whether Rime's library is found and has no librime-lua, whose class names stay in the compiled file
  if (-not $lib) { return $false }
  $dll = Join-Path $lib 'rime.dll'
  if (-not (Test-Path -LiteralPath $dll -PathType Leaf)) { return $false }
  -not (ReadBytes $dll).Contains('LuaTranslator')
}

# `made`, when this script made the file (now or in an earlier run), else `patched`
function How([string]$f) { if (-not (Test-Path -LiteralPath (Join-Path $dir $f)) -or (Listed "made`t$f")) { 'made' } else { 'patched' } }
$made = How $yaml; $dmade = How $dyaml
$lua = Join-Path $dir 'lua'
$madedir = -not (Test-Path -LiteralPath $lua) -or (Listed "madedir`tlua")
RemoveListed
$was = SelectedRaw
New-Item -ItemType Directory -Force -Path $lua | Out-Null
$did = New-Object Collections.Generic.List[string]
# charmodel_jit.lua is the model's code the plugin loads under LuaJIT
foreach ($f in 'sentence_maker.lua', 'charmodel.lua', 'charmodel_jit.lua') {
  Copy-Item -LiteralPath (Join-Path $here $f) -Destination (Join-Path $lua $f) -Force
  $did.Add("file`tlua/$f")
}
Copy-Item -LiteralPath $model -Destination (Join-Path $dir $name) -Force
$did.Add("file`t$name"); $did.Add("file`t$name.cache"); $did.Add("$made`t$yaml")
if ($madedir) { $did.Add("madedir`tlua") }
if ($enable) { $did.Add("$dmade`t$dyaml"); $did.Add("enabled`t$schema") }
# the schema becomes the selected one where user.yaml names another
$switched = $false
if ($was -ne '' -and $was.Replace('"', '').Replace("'", '') -cne $schema) {
  SelectSchema $schema
  $did.Add("selected`t$schema`t$(AsText $was)"); $switched = $true
}
[IO.File]::WriteAllText($list, (($did -join "`n") + "`n"), $utf8)
WriteBytes $target (Text $new)
if ($enable) { WriteBytes $dtarget (Text $dnew) }
$shown = SchemaName $schema
if ($shown -ne '') { $shown = Say ' ({0})' '（{0}）' $shown }
Line 'PinyinLM installed for the schema {0}{1}, in "{2}".' '已把 PinyinLM 装到方案 {0}{1}，目录“{2}”' $schema $shown $dir
if ($enable) { Line 'Added {0} to the schemas in use.' '已启用 {0}' $schema }
if ($switched) { Line 'Switched to {0}.' '已切换到 {0}' $schema }
if (LacksLua) {
  [Console]::Error.WriteLine((Say 'Warning: your Weasel has no librime-lua, and PinyinLM does not work without it. Update Weasel first.' '警告：你的小狼毫没有 librime-lua，PinyinLM 无法工作。请先更新小狼毫'))
}
Line 'Redeploy Rime.' '请重新部署 Rime'
exit 0
