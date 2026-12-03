"""Command line: info, generate, interactive completion and the local web page.

GEN-00 is a base language model. It continues text; it does not follow instructions or chat.
"""

import argparse
import json
import sys
from pathlib import Path

from .generate import Sampling
from .runtime import session

NOTICE = (
    "GEN-00 es un modelo base pequeño: continúa texto, no conversa ni sigue instrucciones, "
    "y suele afirmar cosas falsas."
)


def sampling_from(args):
    return Sampling(
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        greedy=args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )


def show(generator, prompt, sampling, as_json):
    if as_json:
        print(json.dumps(generator.complete(prompt, sampling), ensure_ascii=False, indent=2))
        return
    sys.stdout.write(f"--- prompt (tuyo) ---\n{prompt}\n--- continuación del modelo ---\n")
    for event in generator.stream(prompt, sampling):
        if event["type"] == "token":
            sys.stdout.write(event["text"])
            sys.stdout.flush()
        else:
            sys.stdout.write(event["tail"])
            sys.stdout.write(
                f"\n--- fin: {event['stop_reason']}, {event['new_tokens']} tokens, "
                f"{event['decode_tokens'] / max(event['decode_seconds'], 1e-9):.0f} tok/s ---\n"
            )


def parser():
    root = argparse.ArgumentParser(prog="llm_lab.inference", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def device(action):
        action.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
        action.add_argument("--telemetry", help="CSV of the Windows sampler; required on GPU")

    action = commands.add_parser("info", help="verify and describe the pinned checkpoint")
    device(action)
    for name, text in (("generate", "complete one prompt"), ("complete", "interactive loop")):
        action = commands.add_parser(name, help=text)
        device(action)
        if name == "generate":
            source = action.add_mutually_exclusive_group(required=True)
            source.add_argument("--prompt")
            source.add_argument("--prompt-file", type=Path)
            action.add_argument("--json", action="store_true")
        action.add_argument("--max-new-tokens", type=int, default=128)
        action.add_argument("--seed", type=int, default=20261207)
        action.add_argument("--greedy", action="store_true")
        action.add_argument("--temperature", type=float, default=0.8)
        action.add_argument("--top-k", type=int, default=40)
        action.add_argument("--top-p", type=float, default=0.95)
    action = commands.add_parser("serve", help="local web page on 127.0.0.1 (CPU)")
    action.add_argument("--port", type=int, default=8765)
    return root


def dispatch(args):
    if args.command == "serve":
        from .web import serve

        with session("cpu") as generator:
            serve(generator, args.port)
        return 0
    sampling = None if args.command == "info" else sampling_from(args)
    with session(args.device, telemetry=args.telemetry) as generator:
        if args.command == "info":
            print(json.dumps(generator.info, indent=2))
        elif args.command == "generate":
            prompt = args.prompt
            if prompt is None:
                prompt = args.prompt_file.read_text(encoding="utf-8")
            show(generator, prompt, sampling, args.json)
        else:
            print(NOTICE)
            print("Escribe el comienzo de un texto y pulsa Intro. Línea vacía para salir.")
            while True:
                try:
                    prompt = input("\nprompt> ")
                except (EOFError, KeyboardInterrupt):
                    break
                if not prompt:
                    break
                show(generator, prompt, sampling, False)
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"inference: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
