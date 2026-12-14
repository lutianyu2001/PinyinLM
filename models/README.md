---
license: apache-2.0
language:
- zh
datasets:
- HuggingFaceFW/fineweb-2
- allenai/WildChat-4.8M
- allenai/WildChat-1M
tags:
- input-method
- pinyin
- rime
---

# PinyinLM

<p align="right">
    <strong>English</strong> | <a href="./README/README_CN.md">中文</a>
</p>

Character language models for Chinese sentence conversion in the Rime input method engine. They never see pinyin:
Rime segments the keys and looks words up in its dictionary, and PinyinLM only scores the candidate sentences of that
word lattice, so words added to the dictionary (and words Rime learns as you type) go into sentences without
retraining. It runs in pure Lua inside the stock librime-lua plugin, with a fixed number of model steps per
keystroke, and nothing leaves the device. Code and install instructions: <https://github.com/lutianyu2001/PinyinLM>.

## Files

- `pinyinlm-4x384-ngram.safetensors` (58.6 MB) — the model for the stock plugin (Lua 5.4): 4 layers, hidden size
  384, with a 51 MB character n-gram table. Put it in the Rime user directory, next to `lua/` with the two Lua files
  (`sentence_maker.lua`, `charmodel.lua`) from the code repository.
- `pinyinlm-12x512.safetensors` (22.1 MB) — a larger model for a librime-lua plugin built with LuaJIT (add
  `charmodel_jit.lua`): 12 layers, hidden size 512, no table. LuaJIT runs a model step about seven times faster than
  Lua 5.4, with logits identical bit for bit, so the larger model fits the same latency.
- `pinyinlm-4x384.safetensors` (7.2 MB) — the 4-layer model without the table, for where the 58.6 MB file is too
  large to ship (the web input method); its first candidate is right 2.85 points less often on web and 1.19 less on
  chat.

All three store their block matrices 75% sparse, row by row in int8 with one scale per row; vocabulary, special
tokens and shape are in the file's metadata.

## Model

- Decoder-only Transformer, 6 query heads sharing 2 key/value heads (GQA) in the 4-layer models (8 / 2 in the
  12-layer one), ReLU² feed-forward of four times the hidden size, RoPE, RMSNorm, no biases; context window
  `<|start|>` + 63 tokens.
- In `pinyinlm-4x384-ngram.safetensors`, a character n-gram table after the first layer (after Engram, Cheng et al.
  2026): the current character with the one and two before it, each hashed four ways into the table, 8 rows of 32 int8
  values per state, joined through two projections and a gate. The runtime reads the 8 rows from the model file for
  each state; the table is never loaded into memory.
- Vocabulary: 9,959 tokens — the 8,105 characters of the Table of General Standard Chinese Characters, 1,851 other
  characters seen at least 300 times in the training text, newline, `<|start|>` and `<|unknown|>`.
- Self-normalised output (loss + 0.1·(log Z)², Devlin et al. 2014): raw logits are used as log-probabilities, so a
  state only computes the logits of the characters the lattice needs.

## Training

1. A teacher of 12 layers and hidden size 768, trained 20,000 steps on FineWeb-2 with 3.65% of its sequences from
   chat.
2. Each model trained from random initialization for 24,000 steps, distilled from the teacher (0.8 weight on the
   teacher distribution) and magnitude-pruned to 75% sparsity during training (Zhu & Gupta 2017 schedule). Every
   batch mixes:
   - 3.65% chat: the user turns (never the model replies) of the Chinese conversations in WildChat-4.8M, the
     conversations of the chat test set left out;
   - 6.25% lines preceded directly by the last characters of another line, so that the model learns that a context
     can be unrelated to what is typed; the teacher reads each such line without that prefix, and the prefix itself
     carries no loss;
   - the training part of the confusables set PinyinLM-50K (27,100 rows that each use a word of a group of words with
     the same pinyin, after a context), 8.07% of the sequences for the 4-layer models and 5.21% for the 12-layer one;
   - web text for the rest.
3. A last stage of 3,000 steps at a learning rate of 0.0003, with the chat share raised to 60% (75% for the model
   without the table) and a penalty that pushes each confusables row above the same row with its word swapped for
   another word of its group.

## Training data

- FineWeb-2, `cmn_Hani`, ODC-By 1.0, also subject to the Common Crawl terms of use. Paragraphs are deduplicated
  exactly before training. FineWeb-2 anonymises only email addresses and public IP addresses; other personal
  information, such as names, remains in the training text. The model cannot generate text by itself: it only scores
  sentences made of dictionary words, so it cannot reproduce such text.
- WildChat-4.8M (non-toxic release), ODC-By 1.0: only the user turns. Every conversation that shares a 14-character
  window with any evaluation set is left out.
- The confusables set's training part, written for this model and released with its probe and test parts under
  CC BY 4.0 (`datasets/` of the code repository).

## Evaluation

Real Rime (librime 1.18.0, rime-ice dictionary), every key typed one by one, the plugin's default search (beam 5, 10
extensions scored in full, at most 8 model steps per keystroke, 4 on inputs of more than 64 keys); sentence accuracy =
the first candidate is the whole target sentence. Test sets drawn so that no case overlaps the training text (any
14-character window of the last 10 context characters + target): web (FineWeb-2's test shard, 2,000 cases), chat
(WildChat-1M, 10,000 cases: 5,500 after the message's own context, 2,000 after an unrelated context, 2,500 without a
context), long inputs (40–72 characters, 877 cases); confusables (11,850 cases, right when the tested word stands at
its place in the first candidate); dictionary (SkyDict-12K, 12,197 entries of a personal dictionary, each typed
after the last clauses of its context as one input, right when the part of the first candidate that stands for the
entry is right).

| | Web | Chat | Long input | Confusables | Dictionary |
|---|---|---|---|---|---|
| Luna Pinyin (Rime's default) | 47.2 | 51.3 | 1.9 | 45.3 | 5.9 |
| rime-ice | 58.4 | 63.8 | 5.7 | 55.6 | 12.2 |
| rime-ice + Wanxiang model (418 MB) | 66.2 | 72.4 | 11.7 | 66.9 | 41.2 |
| PinyinLM (58.6 MB, Lua 5.4) | 83.9 | 86.7 | 29.6 | 87.1 | 59.2 |
| PinyinLM 12×512 (22.1 MB, LuaJIT) | 85.7 | 87.8 | 36.8 | 93.6 | 65.0 |
| PinyinLM without the table (7.2 MB, Lua 5.4) | 81.0 | 85.5 | | | |

Scored offline in full on the same lattices (beam 5, every extension of a hypothesis scored, as the paper scores the
language models it compares with), web / chat: PinyinLM 83.9 / 86.8, PinyinLM 12×512 86.0 / 88.0; Qwen3-0.6B-Base
84.7 / 85.3, Qwen3.5-9B-Base 86.4 / 86.9. A character 5-gram of the same training text and vocabulary (KenLM),
scored the same way: 72.5 / 79.0 at 56 MB with the dictionary weight and the word penalty tuned on dev, 80.3 / 84.0
at 1.4 GB.

Per-keystroke latency in real Rime, from the key to the candidates being ready (Ryzen 9 5950X, one core, the first
100 web test inputs, from the 5th key of each on; mean / p95 / p99 / slowest): PinyinLM 41.4 / 78 / 85 / 93 ms, no
key over 100 ms (without the step limit 47.1 / 140 / 218 / 313); PinyinLM 12×512 under LuaJIT 29.6 / 57 / 64 / 70 ms;
rime-ice alone 1.0 / 3.1 / 4.5 / 6.6 ms.

## Intended use and limitations

- Simplified Chinese. Full pinyin is evaluated in full; Xiaohe double pinyin and fuzzy pinyin only on a sample (the
  syllables come from the engine, so any Rime pinyin schema works); traditional Chinese is not evaluated.
- Quality is bounded by the dictionary: a sentence whose words are not in the dictionary cannot be produced.
- Pinyin in the evaluation sets is converted from text, not recorded from people typing.

## License

Apache-2.0. Attribution for the training data: FineWeb-2 by Hugging Face, ODC-By 1.0; WildChat-4.8M by the Allen
Institute for AI, ODC-By 1.0.
