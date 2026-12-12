# PinyinLM's datasets

<p align="right">
    <strong>English</strong> | <a href="./README/README_CN.md">中文</a>
</p>

This directory holds the confusables set, the dictionary set and a list of coined words, under CC BY 4.0
(`LICENSE`). It also holds the recipes that build six test sets cut from public datasets.

Every file is a TSV with a header, except the built test sets.

A record's id is the prefix of its dataset and six digits, such as `C000001`.

| Prefix | Dataset |
|---|---|
| `C` | PinyinLM-50K |
| `D` | SkyDict-12K |
| `N` | the coined words |
| `W` | the public test set `web` |
| `L` | the public test set `long` |
| `O` | the public test set `word` |
| `H` | the public test set `chat` |
| `X` | the public test set `lccc` |
| `M` | the public test set `lmsys` |

## PinyinLM-50K: the confusables set

`PinyinLM-50K/confusables.tsv`: 50,700 sentences, each using one word of a group with the same pinyin (作出 and
做出, 九瓶 and 酒瓶), after a context.

| Column | Content |
|---|---|
| `id` | the row's id |
| `split` | `train` (27,100 rows), `probe` (11,750) or `test` (11,850) |
| `group` | the group of words with the same pinyin |
| `word` | the group's word this row uses |
| `context` | the text before the input |
| `entry` | the input: the word and the rest of its clause |
| `keys` | the full pinyin of the entry, ü typed as v (empty in `train`) |

A case is typed as `keys` after `context`, and is right when `word` stands at its place in the first candidate.
PinyinLM trains on `train` only.

`PinyinLM-50K/one-input.tsv` holds the `test` cases for an input method that reads no context: the end of the context
and the entry are typed as one input. Its columns are those of the dictionary set's `one-input.tsv`, and `word`.

## SkyDict-12K: the dictionary set

`SkyDict-12K/dictionary.tsv`: 12,197 entries of the personal dictionary that the author, Tianyu (Sky) Lu, built up
over ten years of typing, each after a context written for it.

| Column | Content |
|---|---|
| `id` | the row's id |
| `context` | the text before the input |
| `entry` | the dictionary entry |
| `keys` | the full pinyin of the entry, ü typed as v |

`SkyDict-12K/one-input.tsv` holds the same cases as every system types them, the end of the context and the entry as
one input:

| Column | Content |
|---|---|
| `id` | the case's id in `dictionary.tsv` |
| `clause` | the last clauses of the context, at most 12 characters, or the last clause alone when it is longer |
| `entry` | the dictionary entry |
| `keys` | the full pinyin of `clause` and `entry` together, ü typed as v |

A case is right when the part of the first candidate that stands for the entry is right.

## The Coined Words

`coined-words/words.tsv`: 400 two-character words of random characters, in neither PinyinLM's training text
nor rime-ice's dictionary. They test how a system learns a new word.

## Public Test Sets

Six test sets are cut from public datasets. The terms of LMSYS-Chat-1M and LCCC limit the redistribution of
the datasets, so this repository provides build scripts instead of ready-made test sets. One command downloads the
sources and builds the sets.

```bash
bash public-test-sets/scripts/make.sh
```

- All it needs is [uv](https://docs.astral.sh/uv/) or Python 3. It gets its packages by itself and leaves your Python
  environments unchanged.
- The sources (2.0 GB) go into `public-test-sets/sources/` and each set into `public-test-sets/built/<set>/`.
- Every case is checked against its SHA-256. If some do not match, the sets are kept, and an error points to
  `public-test-sets/built/mismatches.tsv`, which lists the id and the expected and actual SHA-256 of each.
- LMSYS-Chat-1M is gated: accept its terms on [its page](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) and
  set `HF_TOKEN` first.
- `bash public-test-sets/scripts/make.sh fineweb2,wildchat,lccc` builds the sets without `lmsys`.

| Set | Source | Dev | Test | A case is |
|---|---|---|---|---|
| `web` | FineWeb-2, `cmn_Hani` test shard | 2,000 | 2,000 | a clause after the text before it |
| `long` | FineWeb-2 | 880 | 877 | 40 to 72 characters after the text before them |
| `word` | FineWeb-2 | 3,818 | 3,815 | one word of a sentence after the words before it |
| `chat` | WildChat-1M | 2,000 | 10,000 | a user's message after the conversation before it |
| `lccc` | LCCC | 2,000 | 2,000 | a message after the dialogue before it |
| `lmsys` | LMSYS-Chat-1M | 2,000 | 2,000 | a user's message after the conversation before it |

### Files of a built set

The files are TSVs without a header, a line a case.

| File | Content | Sets |
|---|---|---|
| `dev.tsv`, `test.tsv` | the cases | all |
| `dev.ids.tsv`, `test.ids.tsv` | the id of the case on the same line | all |
| `all.tsv` | `dev.tsv` followed by `test.tsv` | `web`, `chat`, `lccc`, `lmsys` |
| `dev.unrelated.tsv`, `dev.unrelated.ids.tsv` | 400 more dev cases, typed after an unrelated context | `chat` |
| `dev.groups.tsv`, `dev.unrelated.groups.tsv`, `test.groups.tsv` | the group of the case on the same line | `chat` |

### Columns of a case

| Column | Content | Sets |
|---|---|---|
| `kind` | `word`, or `first` for a sentence's first word, whose `keys` are those of its whole clause | `word`, before `keys` |
| `keys` | the full pinyin of the target, ü typed as v | all |
| `context` | the text before the input | all |
| `target` | the text to type | all |
| `source` | a number from the draw of the cases, which scoring does not use | `long` |

### Groups of `chat`

A group file has two columns: `kind`, and `own_context`, the conversation that stands before the case in its source.

| `kind` | The case is typed after | `dev` | `dev.unrelated` | `test` |
|---|---|---|---|---|
| `related` | its own context | 1,429 | | 5,500 |
| `none` | no context | 571 | | 2,500 |
| `unrelated-same` | another case's context | | 200 | 1,000 |
| `unrelated-cross` | a `web` context | | 200 | 1,000 |

### Recipes

The recipes say how to cut each case out of its source and what was corrected afterwards.

| Path in `public-test-sets/` | Content |
|---|---|
| `locators/sources.tsv` | the source files: size, SHA-256 and place on the Hugging Face Hub |
| `locators/<set>/<split>.tsv` | where each case stands in its source (file, row, line, start, length), without its text |
| `patches/<set>/changes.tsv` | the corrections: cases deleted and inserted, spans of a target or of keys changed, each with a reason |
| `patches/<set>/inserted.tsv` | where each inserted case stands in its source |
| `patches/reasons.tsv` | the codes of the reasons |
| `patches/<set>/checksums.tsv` | the id and SHA-256 of each case |

Text of the sources appears in the recipes in two places only, each row marked by its `reason`:

- `corrected`, `keys` and `reading`: the characters and keys we corrected (`changes.tsv`, `fixes.tsv`).
- `anonymized`: 25 contexts given whole (`texts.tsv`), their personal details replaced by made-up ones.
