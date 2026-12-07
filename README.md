# Token Counter

Count the tokens in a text using [tiktoken](https://github.com/openai/tiktoken) (OpenAI encodings) and/or a [Hugging Face tokenizer](https://huggingface.co/docs/transformers/fast_tokenizers).

Part of my AI Engineer practice: tokenization, embeddings and context windows.

## Problem

- **Input:** a text string.
- **Output:** the number of tokens, and optionally the tokens themselves to show how the text was split.

Token counts depend on the tokenizer, so the result is reported per tokenizer.

## Why it matters

LLM cost, latency and context-window limits are all measured in tokens, not words or characters.

## How to run

Requires Python 3.10+ (tested with 3.14). From the `token-counter` folder, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`solution.py` imports both services, so `transformers` is required even if you only use `count_tokens`.

Run the tests:

```powershell
pytest -v
```

The first run downloads the `bert-base-uncased` tokenizer (a few MB). PyTorch is not needed: `transformers` prints a warning that it is missing, but it can load tokenizers without it.

Use it from Python:

```python
import solution

solution.count_tokens("The weather is nice today")                 # 5 (o200k_base)
solution.count_tokens("The weather is nice today", "cl100k_base")  # 5
solution.count_tokens_hf("hello world")                            # 2 (bert-base-uncased)
solution.count_tokens_hf("hello world", add_special_tokens=True)   # 4 ([CLS] and [SEP] added)
```

## Approach

The project has three files:

| File | Role |
|---|---|
| `tiktokenService.py` | Loads an OpenAI encoding with `tiktoken.get_encoding` and encodes the text. |
| `hfService.py` | Loads a Hugging Face tokenizer with `AutoTokenizer.from_pretrained` and encodes the text. |
| `solution.py` | Public interface: `count_tokens` and `count_tokens_hf`. |

Each service has two functions: `get_tokens_from_string` returns the token IDs and `num_tokens_from_string` returns how many there are. Keeping the IDs available makes it possible to decode them and see how the text was split.

I used two tokenizers:

- **tiktoken** with `o200k_base` as the default, the encoding used by GPT-4o and later models. `cl100k_base` (GPT-4, GPT-3.5) can be passed to compare the two.
- **Hugging Face** with `bert-base-uncased` as the default. Any model name on the Hub works. Special tokens are off by default (`add_special_tokens=False`), so the count covers only the text. When they are on, BERT adds `[CLS]` and `[SEP]`.

## Results

Token counts for the same texts (the word count is `len(text.split())`, for reference):

| Text | Words | `cl100k_base` | `o200k_base` | `bert-base-uncased` |
|---|---:|---:|---:|---:|
| "Machine learning models need a lot of data to generalize well." | 11 | 12 | 13 | 13 |
| "Los modelos de aprendizaje automático necesitan muchos datos para generalizar bien." | 11 | 17 | 13 | 23 |
| "¡Hola! 👋 ¿Cómo estás?\nBien." | 5 | 12 | 11 | 12 |
| "desoxirribonucleico" | 1 | 7 | 6 | 8 |

How a rare word is split:

| Tokenizer | Tokens of "desoxirribonucleico" |
|---|---|
| `cl100k_base` | `des` `ox` `ir` `rib` `on` `ucle` `ico` |
| `o200k_base` | `des` `ox` `irr` `ibon` `ucle` `ico` |
| `bert-base-uncased` | `des` `##ox` `##ir` `##ri` `##bon` `##uc` `##lei` `##co` |

Main findings:

- **Spanish costs more than English, depending on the tokenizer.** With `cl100k_base`, the Spanish sentence takes 17 tokens against 12 for English. With `o200k_base`, both take 13: its vocabulary is larger and more multilingual. BERT, trained mostly on English, needs 23.
- **Emojis can take several tokens.** In `o200k_base`, 👋 is split into 2 byte-level pieces that are not valid characters on their own. A common sequence like `:)` is a single token (`" :)"`, including the leading space).
- **Tokens are not words.** The rare word takes 6 to 8 tokens. In BERT, the `##` prefix marks a piece that continues the previous one.

## What I learned

- Token counts depend on the tokenizer. A count only makes sense next to the name of the encoding or model that produced it.
- Use the encoding that matches the target model: counting with `cl100k_base` for a model that uses `o200k_base` gives the wrong number.
- BPE builds its vocabulary from frequent byte sequences, so common English words are one token while rare words, and text in languages that were less frequent in the training data, are split into several.
- In Hugging Face, `encode()` adds special tokens by default and `tokenize()` returns strings instead of IDs. Both affect the count if you are not careful.
- Since cost and context-window limits are measured in tokens, the same content can cost noticeably more in Spanish than in English, depending on the model.

## References

- [tiktoken](https://github.com/openai/tiktoken)
- [How to count tokens with tiktoken (OpenAI Cookbook)](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken)
- [Hugging Face Transformers: Tokenizers](https://huggingface.co/docs/transformers/fast_tokenizers)
- [Hugging Face LLM Course: Tokenizers](https://huggingface.co/learn/llm-course/chapter2/4)
