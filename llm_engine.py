"""
llm_engine.py

Encapsulates all Hugging Face Transformers interaction: tokenizer/model
loading (with architecture auto-detection and graceful error handling),
prompt tokenization, and streaming text generation.

This module intentionally contains NO argument-parsing or CLI-printing
logic -- that lives in main.py. Keeping the concerns separate makes the
engine reusable and easy to unit test.
"""

from __future__ import annotations

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TextStreamer,
)

# model_type values (from a model's config.json) that correspond to
# encoder-decoder (sequence-to-sequence) architectures.
SEQ2SEQ_MODEL_TYPES = {
    "t5",
    "mt5",
    "longt5",
    "bart",
    "mbart",
    "pegasus",
    "marian",
    "led",
    "blenderbot",
    "blenderbot-small",
    "prophetnet",
    "fsmt",
}

_NETWORK_ERROR_HINTS = (
    "connection",
    "network",
    "timed out",
    "timeout",
    "max retries",
    "failed to resolve",
    "name resolution",
    "temporary failure",
)


class ModelLoadError(Exception):
    """A user-facing, friendly error for any model/tokenizer/generation failure."""


def get_device() -> torch.device:
    """Return the best available device (GPU if present, otherwise CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_network_error(exc: Exception) -> bool:
    return any(hint in str(exc).lower() for hint in _NETWORK_ERROR_HINTS)


def _is_seq2seq(config) -> bool:
    """Decide whether a model is encoder-decoder (Seq2Seq) or causal."""
    model_type = (getattr(config, "model_type", "") or "").lower()
    if model_type in SEQ2SEQ_MODEL_TYPES:
        return True
    architectures = getattr(config, "architectures", None) or []
    return any("ForConditionalGeneration" in arch for arch in architectures)


def load_tokenizer(model_id: str):
    """Load the tokenizer for `model_id`, raising ModelLoadError on failure."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except (OSError, ValueError) as exc:
        if _is_network_error(exc):
            raise ModelLoadError(
                "Network error while downloading the tokenizer. "
                "Please check your internet connection and try again."
            ) from exc
        raise ModelLoadError(
            f"Model '{model_id}' not found or is inaccessible on the Hugging Face Hub."
        ) from exc

    # Many causal models (e.g. GPT-2) ship without a pad token, which
    # triggers a noisy warning during generation. Default it to EOS.
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_model(model_id: str, device: torch.device):
    """
    Load `model_id`, auto-detecting whether it is causal or Seq2Seq.

    Returns a tuple of (model, is_seq2seq: bool).
    Raises ModelLoadError for invalid model IDs, network failures, or
    out-of-memory conditions, with a clean, human-readable message.
    """
    try:
        config = AutoConfig.from_pretrained(model_id)
    except (OSError, ValueError) as exc:
        if _is_network_error(exc):
            raise ModelLoadError(
                "Network error while downloading model configuration. "
                "Please check your internet connection and try again."
            ) from exc
        raise ModelLoadError(
            f"Model '{model_id}' not found or is inaccessible on the Hugging Face Hub."
        ) from exc

    is_seq2seq = _is_seq2seq(config)
    model_class = AutoModelForSeq2SeqLM if is_seq2seq else AutoModelForCausalLM

    try:
        model = model_class.from_pretrained(model_id)
    except (OSError, ValueError) as exc:
        if _is_network_error(exc):
            raise ModelLoadError(
                "Network error while downloading model weights. "
                "Please check your internet connection and try again."
            ) from exc
        raise ModelLoadError(
            f"Model '{model_id}' not found or is inaccessible on the Hugging Face Hub."
        ) from exc
    except (RuntimeError, MemoryError) as exc:
        raise ModelLoadError(
            "Insufficient memory to load the requested model. Try a smaller model "
            "(e.g. gpt2 or google/flan-t5-base)."
        ) from exc

    model.to(device)
    model.eval()
    return model, is_seq2seq


def prepare_inputs(tokenizer, prompt_text: str, device: torch.device):
    """Tokenize `prompt_text` into PyTorch tensors placed on `device`."""
    inputs = tokenizer(prompt_text, return_tensors="pt")
    return {key: tensor.to(device) for key, tensor in inputs.items()}


def generate_text(model, tokenizer, inputs, max_new_tokens: int, temperature: float) -> str:
    """
    Run streaming generation and return the full decoded text once complete.

    Tokens are streamed to stdout in real time via TextStreamer as a side
    effect of model.generate(); the return value is the complete decoded
    output, useful for logging or further processing.
    """
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )

    # Temperature only has an effect when sampling is enabled. Leaving
    # do_sample=False (greedy decoding) at the default temperature avoids
    # unnecessary randomness for users who didn't ask for it.
    if temperature != 1.0:
        generate_kwargs["do_sample"] = True
        generate_kwargs["temperature"] = temperature
    else:
        generate_kwargs["do_sample"] = False

    try:
        with torch.no_grad():
            output_ids = model.generate(**generate_kwargs)
    except (RuntimeError, MemoryError) as exc:
        raise ModelLoadError(
            "Insufficient memory to complete text generation. "
            "Try a smaller model or a lower --max-new-tokens value."
        ) from exc

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)