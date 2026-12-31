# Model Card for PinyinLM

<p align="right">
    <strong>English</strong> | <a href="./README/README_CN.md">中文</a>
</p>

PinyinLM is a family of character language models for whole-sentence pinyin input in the Rime input method engine.
They run in pure Lua inside Rime's librime-lua plugin, on the device, with a fixed number of model steps per key.

## Model Details

### Model Description

- **Model type:** decoder-only Transformer over Chinese characters
- **Language:** Chinese (Simplified)
- **License:** Apache-2.0 (`LICENSE`)

| File | Layers × hidden size | Attention heads (query / key-value) | n-gram table | Size | Runs with |
|---|---|---|---|---|---|
| `pinyinlm-4x384-ngram.safetensors` | 4 × 384 | 6 / 2 | yes, 51 MB | 58.6 MB | librime-lua with Lua 5.4 |
| `pinyinlm-12x512.safetensors` | 12 × 512 | 8 / 2 | no | 22.1 MB | librime-lua built against LuaJIT |
| `pinyinlm-4x384.safetensors` | 4 × 384 | 6 / 2 | no | 7.2 MB | librime-lua with Lua 5.4 |

The models never see pinyin. Rime segments the keys and looks the words up in its dictionary, and PinyinLM scores
the sentences of that word lattice. So words added to the dictionary, or learned by Rime as you type, need no
retraining.

| Component | Choice |
|---|---|
| Blocks | ReLU² feed-forward of four times the hidden size, RoPE, RMSNorm, no biases |
| Context window | `<\|start\|>` and 63 tokens |
| Vocabulary | 9,959 tokens: the 8,105 characters of the Table of General Standard Chinese Characters, 1,851 other characters seen at least 300 times in the training text, newline, `<\|start\|>` and `<\|unknown\|>` |
| Output | self-normalised (loss + 0.1·(log Z)², Devlin et al. 2014), so raw logits serve as log-probabilities and a state computes only the logits of the characters the lattice needs |
| n-gram table | after the first layer (after Engram, Cheng et al. 2026): the current character with the one and two before it, each hashed four ways, 8 rows of 32 int8 values per state, joined through two projections and a gate |
| Weights | block matrices 75% sparse, stored row by row in int8 with one scale per row |

Vocabulary, special tokens and shape are in each file's metadata.

### Model Sources

- **Repository:** <https://github.com/lutianyu2001/PinyinLM>

## Uses

### Direct Use

Whole-sentence pinyin-to-Chinese conversion in Rime. Take the file whose runtime in the table above is yours.

Under LuaJIT a model step runs about seven times faster than under Lua 5.4, so the 12 × 512 model keeps the same
latency.

The model without the table is for where a 58.6 MB file is too large to ship, such as a web page. Its first
candidate is right 2.85 points less often on web text and 1.19 points less often on chat.

### Out-of-Scope Use

The models do not generate text by themselves. They only score sentences made of dictionary words.

## Bias, Risks, and Limitations

- Only simplified Chinese is evaluated. Traditional Chinese is not.
- Full pinyin is evaluated in full. Xiaohe double pinyin and fuzzy pinyin are evaluated only on a sample.
- A sentence with a word that is not in the dictionary cannot be produced.
- The pinyin of the test sets is converted from text, not recorded from people typing.
- FineWeb-2 anonymises only email addresses and public IP addresses, so names remain in the training text.
- Since the models only score sentences, they cannot reproduce such text.

## How to Get Started with the Model

Install the model with the plugin from the code repository. On Linux or macOS:

```bash
git clone https://github.com/lutianyu2001/PinyinLM.git
cd PinyinLM
sh plugin/install.sh
```

Add `--model 12x512` for the 12 × 512 model. The code repository's README covers Windows, other Rime schemas and
[PLIME](https://github.com/lutianyu2001/PLIME), a ready-made input method with the model built in.

## Training Details

### Training Data

| Data | Part used | License |
|---|---|---|
| FineWeb-2 (Hugging Face) | `cmn_Hani`, paragraphs deduplicated exactly | ODC-By 1.0, also subject to the Common Crawl terms of use |
| WildChat-4.8M (Allen Institute for AI), non-toxic release | the user turns of the Chinese conversations, never the model replies | ODC-By 1.0 |
| PinyinLM-50K | the `train` split | CC BY 4.0 |

Every conversation that shares a 14-character window with any test set is left out, and so are the conversations
of the chat test set.

### Training Procedure

1. A 12 × 768 teacher is trained for 20,000 steps on FineWeb-2, with 3.65% of its sequences from chat.
2. Each model is trained from random initialization for 24,000 steps, distilled from the teacher and pruned.
3. A last stage of 3,000 steps raises the share of chat and adds a penalty on the PinyinLM-50K rows.

| Setting | 4-layer models | 12-layer model |
|---|---|---|
| Weight on the teacher distribution | 0.8 | 0.8 |
| Magnitude pruning during training | to 75% sparsity, schedule of Zhu & Gupta 2017 | to 75% sparsity, schedule of Zhu & Gupta 2017 |
| Chat in each batch | 3.65% | 3.65% |
| Lines after the end of an unrelated line | 6.25% | 6.25% |
| PinyinLM-50K rows in each batch | 8.07% | 5.21% |
| Web text | the rest | the rest |
| Last stage: learning rate | 0.0003 | 0.0003 |
| Last stage: chat share | 60% (75% for the model without the table) | 60% |

The lines after an unrelated line teach the model that a context can be unrelated to what is typed. The teacher
reads each such line without that prefix, and the prefix carries no loss.

The penalty pushes each PinyinLM-50K row above the same row with its word swapped for another word of its group.

## Evaluation

### Testing Data, Factors & Metrics

| Test set | Source | Cases | Counted right when |
|---|---|---|---|
| Web | FineWeb-2's test shard | 2,000 | the first candidate is the whole target sentence |
| Chat | WildChat-1M | 10,000: 5,500 after the message's own context, 2,000 after an unrelated context, 2,500 without a context | the first candidate is the whole target sentence |
| Long input | 40–72 characters | 877 | the first candidate is the whole target sentence |
| Confusables | PinyinLM-50K, `test` split | 11,850 | the tested word stands at its place in the first candidate |
| Dictionary | SkyDict-12K | 12,197 | the part of the first candidate that stands for the entry is right |

No case overlaps the training text in any 14-character window of the last 10 context characters and the target.
Dictionary cases are typed as one input: the last clauses of the context, then the entry.

Each system runs in real Rime (librime 1.18.0, the rime-ice dictionary), with every key typed one by one. PinyinLM
uses the plugin's default search:

- **Beam:** 5
- **Extensions scored in full:** 10
- **Model steps per key:** at most 8, and 4 on inputs of more than 64 keys

### Results

Accuracy (%) in real Rime:

| | Web | Chat | Long input | Confusables | Dictionary |
|---|---|---|---|---|---|
| Luna Pinyin (Rime's default) | 47.2 | 51.3 | 1.9 | 45.3 | 5.9 |
| rime-ice | 58.4 | 63.8 | 5.7 | 55.6 | 12.2 |
| rime-ice + Wanxiang model (418 MB) | 66.2 | 72.4 | 11.7 | 66.9 | 41.2 |
| PinyinLM (58.6 MB, Lua 5.4) | 83.9 | 86.7 | 29.6 | 87.1 | 59.2 |
| PinyinLM 12×512 (22.1 MB, LuaJIT) | 85.7 | 87.8 | 36.8 | 93.6 | 65.0 |
| PinyinLM without the table (7.2 MB, Lua 5.4) | 81.0 | 85.5 | | | |

Accuracy (%) scored offline on the same lattices, with beam 5 and every extension of a hypothesis scored, as the
paper scores the language models it compares with:

| | Web | Chat |
|---|---|---|
| PinyinLM | 83.9 | 86.8 |
| PinyinLM 12×512 | 86.0 | 88.0 |
| Qwen3-0.6B-Base | 84.7 | 85.3 |
| Qwen3.5-9B-Base | 86.4 | 86.9 |
| Character 5-gram (KenLM), 56 MB | 72.5 | 79.0 |
| Character 5-gram (KenLM), 1.4 GB | 80.3 | 84.0 |

The 5-grams are trained on the same text with the same vocabulary. The 56 MB one has its dictionary weight and word
penalty tuned on dev.

Latency (ms) per key in real Rime, from the key to the candidates being ready, on one core of a Ryzen 9 5950X. It is
measured on the first 100 web test inputs, from the 5th key of each on:

| | Mean | p95 | p99 | Slowest |
|---|---|---|---|---|
| PinyinLM | 41.4 | 78 | 85 | 93 |
| PinyinLM without the step limit | 47.1 | 140 | 218 | 313 |
| PinyinLM 12×512 under LuaJIT | 29.6 | 57 | 64 | 70 |
| rime-ice alone | 1.0 | 3.1 | 4.5 | 6.6 |

## Model Card Contact

<https://github.com/lutianyu2001/PinyinLM/issues>
