# PinyinLM 的数据集

<p align="right">
    <a href="../README.md">English</a> | <strong>中文</strong>
</p>

本目录存放易混词集、词典集和一份生造词表（均采用 CC BY 4.0 许可，见 `LICENSE`），以及构建六个测试集的配方，这六个测试集均切自公开数据集。

除构建出的测试集外，其余文件都是带表头的 TSV。

一条记录的 id 由它所在数据集的前缀加六位数字组成，例如 `C000001`。

| 前缀 | 数据集 |
|---|---|
| `C` | PinyinLM-50K |
| `D` | SkyDict-12K |
| `N` | 生造词 |
| `W` | 公开数据集上的测试集 `web` |
| `L` | 公开数据集上的测试集 `long` |
| `O` | 公开数据集上的测试集 `word` |
| `H` | 公开数据集上的测试集 `chat` |
| `X` | 公开数据集上的测试集 `lccc` |
| `M` | 公开数据集上的测试集 `lmsys` |

## PinyinLM-50K：易混词集

`PinyinLM-50K/confusables.tsv`：50,700 个句子，每个句子都在一段上下文之后使用一组同音词中的一个（如“作出”和“做出”、“九瓶”和“酒瓶”）。

| 列 | 内容 |
|---|---|
| `id` | 该行的 id |
| `split` | `train`（27,100 行）、`probe`（11,750）或 `test`（11,850） |
| `group` | 同音词组 |
| `word` | 本行使用的该组中的词 |
| `context` | 输入之前的文本 |
| `entry` | 输入：该词及其所在分句的其余部分 |
| `keys` | `entry` 的全拼，ü 键入为 v（`train` 中为空） |

一个用例是在 `context` 之后键入 `keys`；首选候选中 `word` 出现在它该在的位置上，这个用例就算正确。PinyinLM 仅在 `train` 上训练。

`PinyinLM-50K/one-input.tsv` 供不读取上下文的输入法使用，收录全部 `test` 用例，把上下文的末尾和 `entry` 合成一次输入来键入。它的列与词典集的 `one-input.tsv` 相同，另有 `word` 一列。

## SkyDict-12K：词典集

`SkyDict-12K/dictionary.tsv`：一份由作者陆天宇十年打字积累下来的个人词典中的 12,197 个词条，每个词条之前都有一段专为它编写的上下文。

| 列 | 内容 |
|---|---|
| `id` | 该行的 id |
| `context` | 输入之前的文本 |
| `entry` | 词典中的词条 |
| `keys` | `entry` 的全拼，ü 键入为 v |

`SkyDict-12K/one-input.tsv` 是所有系统实际键入的形式，收录同样的用例，把上下文的末尾和词条合成一次输入：

| 列 | 内容 |
|---|---|
| `id` | 该用例在 `dictionary.tsv` 中的 id |
| `clause` | 上下文末尾的几个分句，至多 12 个字符；最后一个分句超过 12 个字符时，只取这一个分句 |
| `entry` | 词典中的词条 |
| `keys` | `clause` 和 `entry` 合在一起的全拼，ü 键入为 v |

首选候选中对应该词条的部分正确，这个用例就算正确。

## 生造词

`coined-words/words.tsv`：400 个由随机选取的汉字组成的双字词。它们既不在 PinyinLM 的训练文本中，也不在 rime-ice 的词典中，用于测试系统如何学习一个新词。

## 公开数据集上的测试集

六个测试集切自公开数据集。由于 LMSYS-Chat-1M 和 LCCC 的协议限制再分发数据集，本仓库没有直接提供可用的测试集，而是提供构建脚本，一条命令即可下载源数据并构建这些测试集。

```bash
bash public-test-sets/scripts/make.sh
```

- 只需要 [uv](https://docs.astral.sh/uv/) 或 Python 3，依赖由脚本自动准备，不会改动你现有的 Python 环境。
- 源数据（2.0 GB）下载到 `public-test-sets/sources/`，各测试集构建到 `public-test-sets/built/<set>/`。
- 构建时会校验每个用例的 SHA-256。如果有用例不符，构建结果仍会保留，脚本会报错提醒，并把这些用例的 id、预期的 SHA-256 和实际的 SHA-256 写入 `public-test-sets/built/mismatches.tsv`。
- LMSYS-Chat-1M 设有访问限制，请先在其[页面](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)上接受条款并设置 `HF_TOKEN`。
- `bash public-test-sets/scripts/make.sh fineweb2,wildchat,lccc` 只构建 `lmsys` 以外的测试集。

| 名称 | 来源 | 开发集 | 测试集 | 一个用例是 |
|---|---|---|---|---|
| `web` | FineWeb-2，`cmn_Hani` 测试分片 | 2,000 | 2,000 | 前文之后的一个分句 |
| `long` | FineWeb-2 | 880 | 877 | 前文之后的 40 至 72 个字符 |
| `word` | FineWeb-2 | 3,818 | 3,815 | 句子中位于前文词语之后的一个词 |
| `chat` | WildChat-1M | 2,000 | 10,000 | 对话前文之后的一条用户消息 |
| `lccc` | LCCC | 2,000 | 2,000 | 对话前文之后的一条消息 |
| `lmsys` | LMSYS-Chat-1M | 2,000 | 2,000 | 对话前文之后的一条用户消息 |

### 构建出的测试集有哪些文件

这些文件都是不带表头的 TSV，每行一个用例。

| 文件 | 内容 | 哪些测试集有 |
|---|---|---|
| `dev.tsv`、`test.tsv` | 用例 | 全部 |
| `dev.ids.tsv`、`test.ids.tsv` | 同一行用例的 id | 全部 |
| `all.tsv` | `dev.tsv` 后面接上 `test.tsv` | `web`、`chat`、`lccc`、`lmsys` |
| `dev.unrelated.tsv`、`dev.unrelated.ids.tsv` | 另外 400 个开发集用例，在无关的上下文之后键入 | `chat` |
| `dev.groups.tsv`、`dev.unrelated.groups.tsv`、`test.groups.tsv` | 同一行用例所在的组 | `chat` |

### 用例的列

| 列 | 内容 | 哪些测试集有 |
|---|---|---|
| `kind` | `word`，句子的第一个词则为 `first`，此时 `keys` 是整个分句的全拼 | `word`，排在 `keys` 之前 |
| `keys` | `target` 的全拼，ü 键入为 v | 全部 |
| `context` | 输入之前的文本 | 全部 |
| `target` | 要键入的文本 | 全部 |
| `source` | 抽取用例时产生的编号，评分时不使用 | `long` |

### `chat` 的组

组文件有两列：`kind` 和 `own_context`，后者是源数据中该用例之前的对话。

| `kind` | 用例在什么之后键入 | `dev` | `dev.unrelated` | `test` |
|---|---|---|---|---|
| `related` | 它自己的上下文 | 1,429 | | 5,500 |
| `none` | 没有上下文 | 571 | | 2,500 |
| `unrelated-same` | 另一个用例的上下文 | | 200 | 1,000 |
| `unrelated-cross` | `web` 的一段上下文 | | 200 | 1,000 |

### 构建配方

构建配方记录每个用例怎样从源数据中切出，以及切出之后做了哪些修正。

| `public-test-sets/` 下的路径 | 内容 |
|---|---|
| `locators/sources.tsv` | 源文件的大小、SHA-256 及其在 Hugging Face Hub 上的位置 |
| `locators/<set>/<split>.tsv` | 每个用例在源数据中的位置（文件、数据行、行号、起始位置、长度），不含用例文本 |
| `patches/<set>/changes.tsv` | 修正：删除和插入的用例、`target` 或 `keys` 中改动的区间，每项都注明原因 |
| `patches/<set>/inserted.tsv` | 每个插入的用例在源数据中的位置 |
| `patches/reasons.tsv` | 各原因代码的含义 |
| `patches/<set>/checksums.tsv` | 每个用例的 id 和 SHA-256 |

源数据的文本在构建配方中只出现在两处，每一行都由 `reason` 标明：

- `corrected`、`keys` 和 `reading`：我们修正过的字和按键（`changes.tsv`、`fixes.tsv`）。
- `anonymized`：完整给出的 25 段上下文（`texts.tsv`），其中的个人信息换成了虚构内容。
