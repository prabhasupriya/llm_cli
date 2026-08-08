# Local LLM CLI

A command-line tool for generating text with local, open-source Large Language
Models via the Hugging Face `transformers` library — no cloud API, no API
key, fully offline after the first download. Responses stream to the
terminal token-by-token in real time.

```
$ python main.py --model gpt2 --prompt "The capital of France is"
Initializing model 'gpt2' on cpu... please wait.
Loaded 'gpt2' as a causal model.

--- Generated output (streaming) ---
 Paris. It is the largest city in France and the seat of the French
 government...
--- Done ---
```

## Features

- **Multi-architecture support** — automatically detects and loads either
  causal models (GPT-2, LLaMA, …) via `AutoModelForCausalLM` or
  sequence-to-sequence models (FLAN-T5, BART, …) via
  `AutoModelForSeq2SeqLM`, based on the model's own config. No hardcoded
  per-model branching.
- **Real-time streaming** — uses `transformers.TextStreamer` so tokens
  appear as they're generated, not all at once at the end.
- **Configurable generation** — control creativity with `--temperature` and
  output length with `--max-new-tokens`.
- **Graceful failure** — invalid model names, missing network access, and
  out-of-memory conditions are all caught and reported with a friendly
  message and a non-zero exit code, never a raw stack trace.
- **Automatic caching** — relies on Hugging Face's built-in cache
  (`~/.cache/huggingface/hub`), so a model is only downloaded once.

## Project Structure

```
local-llm-cli/
├── main.py              # CLI entry point: argument parsing & orchestration
├── llm_engine.py         # Model/tokenizer loading, tokenization, streaming generation
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

`main.py` only knows about CLI concerns (parsing, validation, printing).
`llm_engine.py` only knows about Hugging Face concerns (loading models,
tokenizing, generating). They never mix, which keeps each half easy to
test and swap out independently.

## Setup

### 1. Clone / create the project directory

```bash
git clone https://github.com/prabhasupriya/llm_cli.git
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `torch` is a large download (several hundred MB). The CPU-only
> build is sufficient for the small models used in the examples below. If
> you have an NVIDIA GPU and want CUDA acceleration, install the matching
> `torch` build from [pytorch.org](https://pytorch.org/get-started/locally/)
> first, then run `pip install -r requirements.txt`.

## Usage

```bash
python main.py --model MODEL --prompt "PROMPT TEXT" [--temperature FLOAT] [--max-new-tokens INT]
```

| Flag                | Required | Default | Description                                                                 |
|----------------------|:--------:|:-------:|-------------------------------------------------------------------------------|
| `--model`            | ✅       | —       | Hugging Face model ID, e.g. `gpt2` or `google/flan-t5-base`.                  |
| `--prompt`           | ✅       | —       | The input text prompt fed to the model.                                       |
| `--temperature`      | ❌       | `1.0`   | Sampling temperature (must be `> 0`). Higher values = more random/creative output. Any value other than `1.0` automatically enables sampling. |
| `--max-new-tokens`   | ❌       | `50`    | Maximum number of new tokens to generate.                                     |

Run `python main.py --help` at any time to see this listed directly in the
terminal.

### Example 1 — Causal model (GPT-2)

```bash
python main.py --model gpt2 --prompt "The capital of France is" --max-new-tokens 40
```

### Example 2 — Sequence-to-sequence model (FLAN-T5)

```bash
python main.py --model google/flan-t5-base --prompt "Translate to French: Hello, how are you?" --max-new-tokens 30
```

### Example 3 — Controlling randomness

```bash
# Deterministic (greedy) — same output every run
python main.py --model gpt2 --prompt "Once upon a time" --temperature 1.0 --max-new-tokens 20

# Creative / varied — output changes between runs
python main.py --model gpt2 --prompt "Once upon a time" --temperature 1.5 --max-new-tokens 20
```

The first run for any given `--model` downloads and caches the weights, so
it will take longer. Subsequent runs with the same model ID reuse the
cache and start almost instantly.

## Real-time streaming demo

The screenshot/GIF below shows the CLI printing tokens progressively as
`gpt2` generates a response, rather than pausing and dumping the full
result at once:

![Streaming demo](streaming-demo.gif)
![streaming demo flant](streaming-flant(t5).gif)

> To generate this yourself: screen-record one of the example commands
> above running (e.g. with Xbox Game Bar on Windows, `Win + Alt + R`),
> convert the recording to a GIF (e.g. at ezgif.com/video-to-gif), and
> save it as `streaming-demo.gif` in the project's root folder, alongside
> `main.py`. This replaces the placeholder image above.

## Error Handling Reference

| Scenario                              | Behavior                                                                 |
|-----------------------------------------|---------------------------------------------------------------------------|
| Invalid `--model` (e.g. typo)           | Prints `Error: Model '<name>' not found or is inaccessible...` and exits with status `1`. |
| No internet + model not cached          | Prints a network-error message and exits with status `1`.                 |
| Model too large for available RAM/VRAM  | Prints `Error: Insufficient memory to load the requested model...` and exits with status `1`. |
| `--temperature <= 0`                    | Prints a validation error before any model is loaded and exits with status `1`. |

## FAQ

**Why is my model re-downloading every run?**
It shouldn't be — `from_pretrained()` is called without `force_download`,
so Hugging Face's local cache (`~/.cache/huggingface/hub`) is reused
automatically. Check that your user has write permission to that
directory.

**Why doesn't `--temperature` change the output?**
Temperature only has an effect when sampling is enabled. This CLI
automatically sets `do_sample=True` whenever `--temperature` differs from
the default of `1.0`; at exactly `1.0` it uses deterministic greedy
decoding.

**What models can I use?**
Any causal or sequence-to-sequence text-generation model on the Hugging
Face Hub. For a laptop with modest RAM, stick to small models like `gpt2`
(124M parameters) or `google/flan-t5-base` (250M parameters).

## Youtude link
[watch here](https://youtu.be/dAAX_RVRuFA?si=jYs7ziOY54gYD88S)