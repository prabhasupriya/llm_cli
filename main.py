#!/usr/bin/env python3
"""
main.py

Entry point for the Local LLM CLI. Handles argument parsing and user-facing
orchestration only; all Hugging Face / model logic lives in llm_engine.py.

Usage:
    python main.py --model gpt2 --prompt "The capital of France is"
    python main.py --model google/flan-t5-base --prompt "Translate to French: Hello" \
        --temperature 0.7 --max-new-tokens 40
"""

from __future__ import annotations

import argparse
import sys

from llm_engine import (
    ModelLoadError,
    generate_text,
    get_device,
    load_model,
    load_tokenizer,
    prepare_inputs,
)


def setup_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Generate text locally using a Hugging Face LLM, with real-time streaming output.",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Hugging Face model ID to load (e.g. 'gpt2' or 'google/flan-t5-base').",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Input text prompt to feed into the model.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (must be > 0). Higher = more random. Default: 1.0.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of new tokens to generate. Default: 50.",
    )

    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate parsed arguments, exiting with a clean message on failure."""
    if args.temperature <= 0:
        print("Error: --temperature must be greater than 0.", file=sys.stderr)
        sys.exit(1)

    if args.max_new_tokens <= 0:
        print("Error: --max-new-tokens must be a positive integer.", file=sys.stderr)
        sys.exit(1)

    if not args.prompt.strip():
        print("Error: --prompt must not be empty.", file=sys.stderr)
        sys.exit(1)


def run(args: argparse.Namespace) -> None:
    """Load the model/tokenizer and run streaming generation."""
    device = get_device()

    print(f"Initializing model '{args.model}' on {device}... please wait.")

    tokenizer = load_tokenizer(args.model)
    model, is_seq2seq = load_model(args.model, device)
    architecture = "sequence-to-sequence" if is_seq2seq else "causal"
    print(f"Loaded '{args.model}' as a {architecture} model.\n")

    inputs = prepare_inputs(tokenizer, args.prompt, device)

    print("--- Generated output (streaming) ---")
    generate_text(
        model=model,
        tokenizer=tokenizer,
        inputs=inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print("\n--- Done ---")


def main() -> None:
    parser = setup_parser()
    args = parser.parse_args()
    validate_args(args)

    try:
        run(args)
    except ModelLoadError as exc:
        # Friendly, user-facing errors raised deliberately by llm_engine.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
