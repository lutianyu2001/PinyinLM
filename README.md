# PinyinLM

<p align="right">
    <strong>English</strong> | <a href="./README/README_CN.md">中文</a>
</p>

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/tianyulu/pinyinlm-6b3603144d811035bcd9f14a)<br>
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

PinyinLM is a Transformer for whole-sentence Chinese pinyin input. It runs offline on one CPU core, as a pure-Lua plugin for the unmodified input method engine [Rime](https://rime.im/). The model only scores the sentences that Rime's dictionary allows, so a word added to the dictionary can be used in sentences without retraining.

This repository is the monorepo of the PinyinLM project. It holds:

* The Rime plugin (`plugin/`): see [Installation](#installation) and [Usage](#usage)
* The evaluation scripts (`eval/`) and the tests (`tests/`): see [Evaluation](#evaluation) and [Tests](#tests)
* The models (`models/`): see [Models](#models) and [Performance](#performance)
* The datasets (`datasets/`): see [Datasets](#datasets)

For other resources, please see:

* Ready-to-use input method: [PLIME](https://github.com/lutianyu2001/PLIME), with installers for Windows, macOS, Linux, Android and iOS ([download](https://github.com/lutianyu2001/PLIME/releases/latest))
* Models and datasets on Hugging Face: [PinyinLM collection](https://huggingface.co/collections/tianyulu/pinyinlm-6b3603144d811035bcd9f14a)
* Demo video: https://youtu.be/OVcHIDkd1wo

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Performance](#performance)
- [Datasets](#datasets)
- [Evaluation](#evaluation)
- [Repo Structure](#repo-structure)
- [License](#license)

## Features

- **Reads the context**: the text before the cursor decides between 九瓶 (nine bottles) and 酒瓶 (wine bottles), both typed `jiuping`.
- **Pure Lua**: the plugin runs on the librime-lua that Rime's frontends ship, with no native library to compile or install.
- **Capped work per keystroke**: at most 8 model steps a key (4 on inputs of more than 64 keys); unfinished work carries over to the next key.
- **Local**: it does not access the network and logs no keystrokes.
- **Works with your dictionary**: sentences are built from your schema's words, your user dictionary included.

## Installation

### PLIME (All Supported Platforms)

Download the installer for your system from [PLIME's releases](https://github.com/lutianyu2001/PLIME/releases/latest). It holds the engine, the dictionaries and the model in one package, and [its README](https://github.com/lutianyu2001/PLIME#installation) says how to install it on each system.

### Script (Desktop: Linux, macOS, Windows)

Clone this repository and run the script for your system. On Linux or macOS, in a terminal:

```bash
sh plugin/install.sh
```

On Windows, in the Command Prompt, or with a double click on the file:

```bat
plugin\install.cmd
```

- `--user-dir <RIME_USER_DIR>` names your Rime user directory.
- `--schema <SCHEMA>` names the schema, by its id or by the path of its `.schema.yaml` file.
- `--model 12x512` installs the 12 × 512 model, for a librime-lua built against LuaJIT, and `--model <MODEL_FILE>` any model file. The default is the 4 × 384 model with the n-gram table.
- `--lang zh` or `--lang en` sets the language of the messages.
- `--uninstall` removes what the script installed.

### Manually (Advanced: Any Rime Pinyin Schema)

You need a Rime frontend with librime-lua (many Rime schemas rely on it for their extra features, so the common frontends already include it). The steps below use [rime-ice](https://github.com/iDvel/rime-ice); for another pinyin schema, name the patch file after that schema.

1. Copy the plugin and the model you want to use into your Rime user directory:

   ```bash
   mkdir -p <RIME_USER_DIR>/lua
   cp plugin/sentence_maker.lua plugin/charmodel.lua plugin/charmodel_jit.lua <RIME_USER_DIR>/lua/
   cp models/<MODEL_FILE> <RIME_USER_DIR>/
   ```

2. Add this to `<RIME_USER_DIR>/rime_ice.custom.yaml`:

   ```yaml
   patch:
     engine/translators/@before 0: lua_translator@*sentence_maker
     engine/filters/+:
       - lua_filter@*sentence_maker*rank
     pin_cand_filter: []
     sentence_maker/model: <MODEL_PATH>
   ```

   `<MODEL_PATH>` is the path of the model relative to `<RIME_USER_DIR>`, such as `pinyinlm-4x384-ngram.safetensors`. [Models](#models) lists the models and what each is for.

   `pin_cand_filter: []` clears rime-ice's pinned candidates, which would otherwise come before the sentence. Leave it out for a schema without them.

3. Redeploy Rime.

### Tested Frontends

| System | Frontend | Tested with |
|---|---|---|
| Windows | Weasel | 0.17.4 |
| macOS | Squirrel | 1.1.2 |
| macOS | Fcitx5 for macOS | 0.4.2 |
| Linux | Fcitx5 | Ubuntu 24.04, Debian 13, Fedora 44, Arch Linux |
| Linux | IBus | Ubuntu 24.04 |
| Linux | Fcitx 4 | Ubuntu 24.04 |

On Linux, librime must be 1.10 or newer, and its librime-lua built with Lua 5.4 or newer, or with LuaJIT. On Fedora, also install `librime-lua`.

## Usage

Type pinyin as usual. The first candidate is the whole sentence, and once committed it becomes the context of the next one. Positions 2 to 5 hold words, ordered by the best sentence that starts with each.

The header of `plugin/sentence_maker.lua` lists every setting of the plugin.

### Without an Input Method

`replay.sh` types pinyin key by key into a headless Rime and prints the time and the sentence of each keystroke, then the first candidates. Each input line holds the keys and, after a tab, the text before the cursor, if any. It needs gcc and a librime with librime-lua installed under `<LIBRIME_PREFIX>`.

```bash
RIME_PREFIX=<LIBRIME_PREFIX> eval/setup_user.sh <RIME_ICE_CLONE> <USER_DIR> sentence_maker "$PWD/models/pinyinlm-4x384-ngram.safetensors"
printf 'xianzaizhishengxiajiuping\t箱子里本来有十二瓶水\nxiexienibangwogai\n' | eval/replay.sh <USER_DIR> 5
```

`setup_user.sh` clones rime-ice into `<RIME_ICE_CLONE>` when it is not there and makes a Rime user directory of its own in `<USER_DIR>`. `eval/replay.example.txt` shows the output.

### Tests

`tests/run.sh` runs every test of the plugin in a temporary directory and reports which passed:

```bash
RIME_PREFIX=<LIBRIME_PREFIX> bash tests/run.sh <RIME_ICE_CLONE> models/pinyinlm-4x384-ngram.safetensors
```

Its header lists what the tests need. Set `JIT_PREFIX` to a librime built against LuaJIT to run the LuaJIT test too.

On Windows, `tests\install_files.cmd` tests `plugin\install.cmd` in a temporary directory. It needs no Rime.

## Models

| File | Layers × hidden size | Size | For |
|---|---|---|---|
| `models/pinyinlm-4x384-ngram.safetensors` | 4 × 384, with a character n-gram table | 58.6 MB | librime-lua with plain Lua (PLIME's Standard model) |
| `models/pinyinlm-12x512.safetensors` | 12 × 512 | 22.1 MB | librime-lua built against LuaJIT (PLIME's Large model) |
| `models/pinyinlm-4x384.safetensors` | 4 × 384 | 7.2 MB | where 58.6 MB is too large to ship, such as a web page |

All three are int8. [`models/README.md`](models/README.md) is the model card, with the training data and their licenses. The models are also on Hugging Face as [tianyulu/PinyinLM](https://huggingface.co/tianyulu/PinyinLM).

## Performance

Sentence accuracy (%) in Rime with rime-ice, with context:

| System | Size | Web | Chat | Long input | Confusables | Dictionary |
|---|---|---|---|---|---|---|
| rime-ice | | 58.4 | 63.8 | 5.7 | 55.6 | 12.2 |
| rime-ice + Wanxiang model | 418 MB | 66.2 | 72.4 | 11.7 | 66.9 | 41.2 |
| rime-ice + PinyinLM 4×384 n-gram | 59 MB | 83.9 | 86.7 | 29.6 | 87.1 | 59.2 |
| rime-ice + PinyinLM 12×512 (LuaJIT) | 22 MB | 85.7 | 87.8 | 36.8 | 93.6 | 65.0 |

Against off-the-shelf input methods, typed without context:

| System | Web | Chat | Confusables | Dictionary |
|---|---|---|---|---|
| Google Input Tools | 75.3 | 75.6 | 71.9 | 45.7 |
| Apple Pinyin | 72.2 | 76.0 | 70.9 | 44.7 |
| PinyinLM 4×384 n-gram in Rime | 78.5 | 85.1 | 83.1 | 59.2 |

With the 4×384 n-gram model, a keystroke takes 41 ms on average and 85 ms at the 99th percentile (one core of a Ryzen 9 5950X).

## Datasets

[`datasets/`](datasets/README.md) holds the confusables set PinyinLM-50K (50,700 sentences), the dictionary set SkyDict-12K (12,197 entries) and a list of 400 coined words, all under CC BY 4.0. The two sets are also on Hugging Face, where `load_dataset` loads them: [tianyulu/PinyinLM-50K](https://huggingface.co/datasets/tianyulu/PinyinLM-50K) and [tianyulu/SkyDict-12K](https://huggingface.co/datasets/tianyulu/SkyDict-12K).

The other test sets are cut from public datasets and published as recipes. This builds them in `datasets/public-test-sets/built/`:

```bash
bash datasets/public-test-sets/scripts/make.sh
```

It needs [uv](https://docs.astral.sh/uv/) or Python 3, and downloads 2.0 GB (0.5 GB without LMSYS-Chat-1M). One source, LMSYS-Chat-1M, is gated: accept its terms on [its page](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) and set `HF_TOKEN` first, or run `bash datasets/public-test-sets/scripts/make.sh fineweb2,wildchat,lccc` to build the sets without it.

## Evaluation

`eval/rank_eval.py` types a test set into a headless Rime and scores the first candidates. It needs Python 3, gcc and librime 1.18.0 or newer with librime-lua.

1. Set up `<USER_DIR>` with `setup_user.sh`, as in [Without an Input Method](#without-an-input-method). The 12 × 512 model needs a `<LIBRIME_PREFIX>` whose librime-lua is built against LuaJIT. For the rime-ice row of [Performance](#performance), give `none` instead of `sentence_maker <MODEL>`.

2. Type a test set, then print its scores:

   ```bash
   python3 eval/rank_eval.py run <USER_DIR> <TEST_SET> <OUT_DIR>
   python3 eval/rank_eval.py score <OUT_DIR>
   ```

   | Test set | `<TEST_SET>` | Options of `run` |
   |---|---|---|
   | Web | `datasets/public-test-sets/built/web/test.tsv` | `--no-context` for the accuracy without context |
   | Chat | `datasets/public-test-sets/built/chat/test.tsv` | |
   | Long input | `datasets/public-test-sets/built/long/test.tsv` | |
   | Confusables | `datasets/PinyinLM-50K/confusables.tsv`, or `one-input.tsv` beside it for the accuracy without context | |
   | Dictionary | `datasets/SkyDict-12K/one-input.tsv` | |

The accuracy is the figure after `1st`. For the chat set without context, it is the one on the line `sentence, no context`. The [public test sets](#datasets) have to be built first.

`run` types in 4 processes of about 0.6 GB each; `--jobs <N>` sets another number. `python3 eval/rank_eval.py run --help` lists its other options, and the header of `eval/driver.c` the environment variables the driver reads, which `--env` passes to it.

## Repo Structure

| Path | Content |
|---|---|
| `models/` | The three models and their model card |
| `plugin/sentence_maker.lua` | The plugin: the word lattice, the beam search and the word ranking |
| `plugin/charmodel.lua` | The Transformer in pure Lua |
| `plugin/charmodel_jit.lua` | The same Transformer for LuaJIT |
| `plugin/install.sh`, `install.cmd` | Installs the plugin into a Rime user directory, and removes it |
| `eval/setup_user.sh`, `replay.sh`, `rank_eval.py` | Setting up a headless Rime, replaying keystrokes and measuring accuracy |
| `tests/` | The plugin's tests |
| `datasets/` | The confusables and dictionary sets, and the recipes and scripts that build the other test sets |

## License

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
