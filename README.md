# PinyinLM

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

PinyinLM is a Transformer for whole-sentence Chinese pinyin input. It runs offline, on one CPU core, as a pure-Lua plugin for the unmodified open-source input method engine [Rime](https://rime.im). Pronunciations stay in Rime's dictionary and the model only scores the candidates of the engine's word lattice, so new words can be used in sentences without retraining.

- **Ready-to-use input method**: [PLIME](https://github.com/lutianyu2001/PLIME), with installers for Windows, macOS, Linux, Android and iOS ([download](https://github.com/lutianyu2001/PLIME/releases/latest))
- **Demo video**: <https://youtu.be/OVcHIDkd1wo>

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Performance](#performance)
- [Repo Structure](#repo-structure)
- [License](#license)

## Features

- **Reads the context**: the text already committed decides between homophones, such as 九瓶 (nine bottles) and 酒瓶 (wine bottles), both typed `jiuping`.
- **Pure Lua**: the plugin runs on the librime-lua that Rime's frontends ship, with no native library to compile or install.
- **Capped work per keystroke**: at most 4 model steps run at each key, and unfinished work carries over to the next one.
- **Local**: it does not access the network and logs no keystrokes.
- **Works with your dictionary**: the lattice is built from the words that your schema's own translator returns, your user dictionary included.

## Installation

### From PLIME (Recommended)

Download the installer for your system from [PLIME's releases](https://github.com/lutianyu2001/PLIME/releases/latest). It holds the engine, the dictionaries and the model in one package, and [its README](https://github.com/lutianyu2001/PLIME#installation) says how to install it on each system.

### Into Your Own Rime Schema

You need a Rime frontend with librime-lua. The steps below use [rime-ice](https://github.com/iDvel/rime-ice); for another pinyin schema, name the patch file after that schema.

1. Copy the plugin and the model into your Rime user directory:

   ```bash
   mkdir -p <RIME_USER_DIR>/lua
   cp pinyinlm/sentence/sentence_maker.lua pinyinlm/sentence/charmodel.lua <RIME_USER_DIR>/lua/
   cp models/pinyinlm.safetensors <RIME_USER_DIR>/
   ```

2. Add this to `<RIME_USER_DIR>/rime_ice.custom.yaml`:

   ```yaml
   patch:
     engine/translators/@before 0: lua_translator@*sentence_maker
     engine/filters/+:
       - lua_filter@*sentence_maker*rank
     pin_cand_filter: []
     sentence_maker/model: pinyinlm.safetensors
   ```

   `pin_cand_filter: []` clears rime-ice's pinned candidates, which would otherwise come before the sentence. Leave it out for a schema without them.

3. Redeploy Rime. The plugin builds a cache of its compute kernel (`pinyinlm.safetensors.cache`) the first time it loads the model.

For a librime-lua built against LuaJIT, also copy `pinyinlm/sentence/charmodel_jit.lua` into `lua/`. The larger model then fits the same latency: use `models/pinyinlm-12x512.safetensors`.

## Usage

Type pinyin as usual. The first candidate is the whole sentence, and once committed it becomes the context of the next one. Positions 2 to 5 hold words, ordered by the best sentence that starts with each.

The header of `pinyinlm/sentence/sentence_maker.lua` lists every setting of the plugin.

### Without an Input Method

`replay.sh` types pinyin key by key into a headless Rime and prints the time and the candidates of each keystroke. It needs gcc and a librime with librime-lua installed under `<LIBRIME_PREFIX>`.

```bash
RIME_PREFIX=<LIBRIME_PREFIX> pinyinlm/sentence/setup_user.sh <RIME_ICE_CLONE> <USER_DIR> sentence_maker "$PWD/models/pinyinlm.safetensors"
printf 'quguangzhouwanba\nxingfumeimandezhuyuan\n' | pinyinlm/sentence/replay.sh <USER_DIR> 5
```

`setup_user.sh` clones rime-ice into `<RIME_ICE_CLONE>` when it is not there and makes a Rime user directory of its own in `<USER_DIR>`. `pinyinlm/sentence/replay.example.txt` shows the output.

## Models

| File | Layers × hidden size | Size | For |
|---|---|---|---|
| `models/pinyinlm.safetensors` | 4 × 384, with a character n-gram table | 58.6 MB | librime-lua with plain Lua (PLIME's Standard model) |
| `models/pinyinlm-12x512.safetensors` | 12 × 512 | 22.1 MB | librime-lua built against LuaJIT (PLIME's Large model) |

Both are int8 and trained on the Chinese part of FineWeb-2 (ODC-By 1.0) and the user messages of WildChat-4.8M (ODC-By 1.0), with designed sentences on confusable homophones.

## Performance

Sentence accuracy in Rime, with context:

| System | Size | Web | Chat |
|---|---|---|---|
| rime-ice | | 57.1% | 62.8% |
| rime-ice + Wanxiang n-gram model | 418 MB | 65.1% | 71.5% |
| rime-ice + PinyinLM | 59 MB | 80.6% | 84.3% |

Against off-the-shelf input methods, typed without context:

| System | Confusable homophones | Web | Chat |
|---|---|---|---|
| Google Input Tools | 73.3% | 73.2% | 74.4% |
| Apple Pinyin | 72.3% | 69.7% | 74.9% |
| PinyinLM in Rime | 82.1% | 75.5% | 82.6% |

A keystroke takes 31 ms on average and 58 ms at the 99th percentile, on one core of a Ryzen 9 5950X without a GPU.

## Repo Structure

| Path | Content |
|---|---|
| `models/` | The two models |
| `pinyinlm/sentence/sentence_maker.lua` | The plugin: the word lattice, the beam search and the word ranking |
| `pinyinlm/sentence/charmodel.lua` | The Transformer in pure Lua |
| `pinyinlm/sentence/charmodel_jit.lua` | The same Transformer for LuaJIT |
| `pinyinlm/sentence/setup_user.sh`, `replay.sh`, `rank_eval.py` | Setting up a headless Rime, replaying keystrokes and measuring accuracy |
| `pinyinlm/sentence/tests/` | The plugin's tests |

## License

Copyright 2026 Tianyu (Sky) Lu

The entire repository is licensed under the Apache License, Version 2.0 
(the "License"); you may not use any file in this repository except in 
compliance with the License. You may obtain a copy of the License at

```plaintext
http://www.apache.org/licenses/LICENSE-2.0
```

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
