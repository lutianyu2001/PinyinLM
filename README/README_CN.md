# PinyinLM

<p align="right">
    <a href="../README.md">English</a> | <strong>中文</strong>
</p>

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/tianyulu/pinyinlm-6b3603144d811035bcd9f14a)<br>
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

PinyinLM 是一个用于整句中文拼音输入的 Transformer。它作为未经修改的输入法引擎 [Rime](https://rime.im/) 的纯 Lua 插件，在单个 CPU 核心上离线运行。模型只对 Rime 词典允许的句子打分，因此向词典新增词语后，无需重新训练即可在句子中使用该词。

本仓库是 PinyinLM 项目的 monorepo，其中包含：

* Rime 插件（`plugin/`）：参见[安装](#安装)和[用法](#用法)
* 评测脚本（`eval/`）和测试（`tests/`）：参见[评测](#评测)和[测试](#测试)
* 模型（`models/`）：参见[模型](#模型)和[性能](#性能)
* 数据集（`datasets/`）：参见[数据集](#数据集)

其他资源请参见：

* 开箱即用的输入法：[PLIME](https://github.com/lutianyu2001/PLIME)，提供适用于 Windows、macOS、Linux、Android 和 iOS 的安装包（[下载](https://github.com/lutianyu2001/PLIME/releases/latest)）
* Hugging Face 上的模型和数据集：[PinyinLM 合集](https://huggingface.co/collections/tianyulu/pinyinlm-6b3603144d811035bcd9f14a)
* 演示视频：https://youtu.be/OVcHIDkd1wo

## 目录

- [特性](#特性)
- [安装](#安装)
- [用法](#用法)
- [模型](#模型)
- [性能](#性能)
- [数据集](#数据集)
- [评测](#评测)
- [仓库结构](#仓库结构)
- [许可证](#许可证)

## 特性

- **读取上下文**：光标前的文本决定 `jiuping` 是“九瓶”还是“酒瓶”。
- **纯 Lua 插件**：插件运行在 Rime 各前端随附的 librime-lua 上，无需编译或安装原生库。
- **每次按键的计算量有上限**：每次按键最多算 8 步模型（输入超过 64 键后最多 4 步），没算完的部分留到下一次按键继续。
- **本地运行**：不访问网络，也不记录击键。
- **兼容你的词典**：句子由你所用方案中的词构成，也包括你的用户词典。

## 安装

### PLIME（支持的全部平台）

从 [PLIME 的发布页面](https://github.com/lutianyu2001/PLIME/releases/latest) 下载适用于你的系统的安装程序。它把引擎、词典和模型放在同一个包内，[其 README](https://github.com/lutianyu2001/PLIME#installation) 说明了如何在各个系统上安装。

### 脚本（桌面端：Linux、macOS、Windows）

克隆本仓库，再运行适用于你所用系统的脚本。在 Linux 或 macOS 上，请在终端中执行：

```bash
sh plugin/install.sh
```

在 Windows 上，请在命令提示符中执行，或双击该文件：

```bat
plugin\install.cmd
```

- `--user-dir <RIME_USER_DIR>` 用于指定 Rime 用户目录。
- `--schema <SCHEMA>` 用于指定方案，取值可以是方案的 id，也可以是其 `.schema.yaml` 文件的路径。
- `--model 12x512` 会安装 12 × 512 模型，适用于基于 LuaJIT 构建的 librime-lua。`--model <MODEL_FILE>` 则可安装任意模型文件。默认安装带 n-gram 表的 4 × 384 模型。
- `--lang zh` 或 `--lang en` 可设置提示信息的语言。
- `--uninstall` 会卸载脚本安装的内容。

### 手动（进阶：任意 Rime 拼音方案）

需要使用带有 librime-lua 的 Rime 前端（许多 Rime 方案的扩展功能都要靠它实现，因此常用的前端都已自带）。以下步骤以 [rime-ice](https://github.com/iDvel/rime-ice) 为例；如果使用其他拼音方案，请将补丁文件命名为该方案的名称。

1. 将插件和要使用的模型复制到 Rime 用户目录：

   ```bash
   mkdir -p <RIME_USER_DIR>/lua
   cp plugin/sentence_maker.lua plugin/charmodel.lua plugin/charmodel_jit.lua <RIME_USER_DIR>/lua/
   cp models/<MODEL_FILE> <RIME_USER_DIR>/
   ```

2. 在 `<RIME_USER_DIR>/rime_ice.custom.yaml` 中添加以下内容：

   ```yaml
   patch:
     engine/translators/@before 0: lua_translator@*sentence_maker
     engine/filters/+:
       - lua_filter@*sentence_maker*rank
     pin_cand_filter: []
     sentence_maker/model: <MODEL_PATH>
   ```

   `<MODEL_PATH>` 是模型相对于 `<RIME_USER_DIR>` 的路径，例如 `pinyinlm-4x384-ngram.safetensors`。可用的模型及其适用场景见[模型](#模型)。

   `pin_cand_filter: []` 用于清空 rime-ice 的置顶候选项，否则这些候选项会排在整句之前。如果所用方案没有置顶候选项，请省略这一行。

3. 重新部署 Rime。

### 测试可用的前端

| 系统 | 前端 | 测试版本或系统 |
|---|---|---|
| Windows | 小狼毫（Weasel） | 0.17.4 |
| macOS | 鼠须管（Squirrel） | 1.1.2 |
| macOS | Fcitx5 macOS 版 | 0.4.2 |
| Linux | Fcitx5 | Ubuntu 24.04、Debian 13、Fedora 44、Arch Linux |
| Linux | IBus | Ubuntu 24.04 |
| Linux | Fcitx 4 | Ubuntu 24.04 |

Linux 上的 librime 需为 1.10 或更高版本，librime-lua 需基于 Lua 5.4 或更高版本，或基于 LuaJIT 构建。Fedora 还需另外安装 `librime-lua`。

## 用法

照常输入拼音。第一个候选是整句，上屏后就会成为下一句的上下文。第 2 到第 5 个候选是词语，按以该词开头的最佳整句排序。

`plugin/sentence_maker.lua` 的文件头列出了插件的全部设置项。

### 不使用输入法

`replay.sh` 会逐键把拼音输入到无界面的 Rime 中，打印每次按键的耗时和整句，最后列出前几个候选。输入的每一行是一串按键；如果光标前已有文本，用制表符隔开，写在按键后面。它需要 gcc，以及一个安装在 `<LIBRIME_PREFIX>` 下、带 librime-lua 的 librime。

```bash
RIME_PREFIX=<LIBRIME_PREFIX> eval/setup_user.sh <RIME_ICE_CLONE> <USER_DIR> sentence_maker "$PWD/models/pinyinlm-4x384-ngram.safetensors"
printf 'xianzaizhishengxiajiuping\t箱子里本来有十二瓶水\nxiexienibangwogai\n' | eval/replay.sh <USER_DIR> 5
```

如果 `<RIME_ICE_CLONE>` 中还没有 rime-ice，`setup_user.sh` 会将它克隆到该目录，并在 `<USER_DIR>` 下建立一份独立的 Rime 用户目录。`eval/replay.example.txt` 展示了输出结果。

### 测试

`tests/run.sh` 会在临时目录中运行该插件的全部测试，并报告哪些测试通过：

```bash
RIME_PREFIX=<LIBRIME_PREFIX> bash tests/run.sh <RIME_ICE_CLONE> models/pinyinlm-4x384-ngram.safetensors
```

脚本开头列出了测试所需的条件。要同时运行 LuaJIT 测试，请将 `JIT_PREFIX` 设置为基于 LuaJIT 构建的 librime。

在 Windows 上，`tests\install_files.cmd` 会在临时目录中测试 `plugin\install.cmd`。它不需要 Rime。

## 模型

| 文件 | 层数 × 隐藏维度 | 大小 | 适用场景 |
|---|---|---|---|
| `models/pinyinlm-4x384-ngram.safetensors` | 4 × 384，带字符 n-gram 表 | 58.6 MB | 使用普通 Lua 的 librime-lua（PLIME 的标准模型） |
| `models/pinyinlm-12x512.safetensors` | 12 × 512 | 22.1 MB | 基于 LuaJIT 构建的 librime-lua（PLIME 的大型模型） |
| `models/pinyinlm-4x384.safetensors` | 4 × 384 | 7.2 MB | 58.6 MB 的模型过大、不便分发的场景，例如网页 |

三个模型都是 int8。[`models/README.md`](../models/README/README_CN.md) 是模型卡，其中包含训练数据及其许可证。这些模型也发布在 Hugging Face 的 [tianyulu/PinyinLM](https://huggingface.co/tianyulu/PinyinLM) 上。

## 性能

在 Rime 中搭配 rime-ice 并使用上下文时的句子准确率（%）：

| 系统 | 大小 | 网页 | 聊天 | 长输入 | 易混词 | 词典集 |
|---|---|---|---|---|---|---|
| rime-ice | | 58.4 | 63.8 | 5.7 | 55.6 | 12.2 |
| rime-ice + 万象模型 | 418 MB | 66.2 | 72.4 | 11.7 | 66.9 | 41.2 |
| rime-ice + PinyinLM 4×384 n-gram | 59 MB | 83.9 | 86.7 | 29.6 | 87.1 | 59.2 |
| rime-ice + PinyinLM 12×512（LuaJIT） | 22 MB | 85.7 | 87.8 | 36.8 | 93.6 | 65.0 |

在不使用上下文的情况下，与现成输入法对比：

| 系统 | 网页 | 聊天 | 易混词 | 词典集 |
|---|---|---|---|---|
| Google Input Tools | 75.3 | 75.6 | 71.9 | 45.7 |
| Apple Pinyin | 72.2 | 76.0 | 70.9 | 44.7 |
| Rime 中的 PinyinLM 4×384 n-gram | 78.5 | 85.1 | 83.1 | 59.2 |

使用 4×384 n-gram 模型时，每次按键平均耗时 41 ms，P99 为 85 ms（在 Ryzen 9 5950X 的单个核心上测得）。

## 数据集

[`datasets/`](../datasets/README/README_CN.md) 收录了易混词集 PinyinLM-50K（50,700 句）、词典集 SkyDict-12K（12,197 条）以及一份 400 个生造词的词表，均采用 CC BY 4.0 许可。这两个数据集也发布在 Hugging Face 上，可通过 `load_dataset` 加载：[tianyulu/PinyinLM-50K](https://huggingface.co/datasets/tianyulu/PinyinLM-50K) 和 [tianyulu/SkyDict-12K](https://huggingface.co/datasets/tianyulu/SkyDict-12K)。

其余测试集从公开数据集中切分而来，并以构建方案的形式发布。运行以下命令可在 `datasets/public-test-sets/built/` 中构建这些测试集：

```bash
bash datasets/public-test-sets/scripts/make.sh
```

运行该命令需要 [uv](https://docs.astral.sh/uv/) 或 Python 3；运行时会下载 2.0 GB 数据（不包含 LMSYS-Chat-1M 时为 0.5 GB）。其中一个数据源 LMSYS-Chat-1M 访问受限。你需要先在[其页面](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)接受其条款并设置 `HF_TOKEN`，或者改为运行 `bash datasets/public-test-sets/scripts/make.sh fineweb2,wildchat,lccc` 构建不包含它的测试集。

## 评测

`eval/rank_eval.py` 将测试集逐条键入无界面的 Rime，并为首选候选评分。运行它需要 Python 3、gcc，以及 1.18.0 或更高版本、带有 librime-lua 的 librime。

1. 按照[不使用输入法](#不使用输入法)一节，用 `setup_user.sh` 建立 `<USER_DIR>`。使用 12 × 512 模型时，`<LIBRIME_PREFIX>` 中的 librime-lua 需基于 LuaJIT 构建。[性能](#性能)中 rime-ice 那一行，用 `none` 代替 `sentence_maker <MODEL>`。

2. 键入测试集，然后输出分数：

   ```bash
   python3 eval/rank_eval.py run <USER_DIR> <TEST_SET> <OUT_DIR>
   python3 eval/rank_eval.py score <OUT_DIR>
   ```

   | 测试集 | `<TEST_SET>` | `run` 的选项 |
   |---|---|---|
   | 网页 | `datasets/public-test-sets/built/web/test.tsv` | 测不使用上下文的准确率时加 `--no-context` |
   | 聊天 | `datasets/public-test-sets/built/chat/test.tsv` | |
   | 长输入 | `datasets/public-test-sets/built/long/test.tsv` | |
   | 易混词 | `datasets/PinyinLM-50K/confusables.tsv`；测不使用上下文的准确率时用同目录的 `one-input.tsv` | |
   | 词典集 | `datasets/SkyDict-12K/one-input.tsv` | |

准确率是 `1st` 后面的数字。聊天集不使用上下文的准确率见 `sentence, no context` 一行。[公开数据集上的测试集](#数据集)需要先构建。

`run` 默认使用 4 个进程，每个约占 0.6 GB 内存，可用 `--jobs <N>` 更改进程数。`python3 eval/rank_eval.py run --help` 会列出其他选项。驱动读取的环境变量列在 `eval/driver.c` 的文件头中，由 `--env` 传给驱动。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `models/` | 三个模型及其模型卡 |
| `plugin/sentence_maker.lua` | 插件：包含词格、束搜索和词排序 |
| `plugin/charmodel.lua` | 用纯 Lua 实现的 Transformer |
| `plugin/charmodel_jit.lua` | 同一 Transformer 的 LuaJIT 版本 |
| `plugin/install.sh`、`install.cmd` | 将插件安装到 Rime 用户目录，也可将其移除 |
| `eval/setup_user.sh`, `replay.sh`, `rank_eval.py` | 搭建无界面 Rime、回放击键，并测量准确率 |
| `tests/` | 插件的测试 |
| `datasets/` | 易混词集和词典集，以及构建其他测试集的配方和脚本 |

## 许可证

Copyright 2026 Tianyu (Sky) Lu

The repository is licensed under the Apache License, Version 2.0
(the "License"), except `datasets/PinyinLM-50K/`, `datasets/SkyDict-12K/` and
`datasets/coined-words/`, which are licensed under the Creative Commons Attribution 4.0 International License
(`datasets/LICENSE`). You may not use any other file in this repository except in
compliance with the License. You may obtain a copy of the License at

```plaintext
http://www.apache.org/licenses/LICENSE-2.0
```

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
