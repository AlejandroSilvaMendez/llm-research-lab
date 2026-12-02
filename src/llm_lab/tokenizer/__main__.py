"""Train and evaluate the Phase 03 tokenizer, or use a saved artifact.

Encode reads exact UTF-8 from stdin and writes a JSON ID array.
Decode reads that array and writes UTF-8 without a trailing newline.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from llm_lab.data.acquisition import read_json

from .core import ByteLevelBPE
from .experiment import SPLITS, ApprovedCorpus, evaluate, train_tokenizer, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "train", "evaluate"):
        action = sub.add_parser(command)
        action.add_argument("--config", type=Path, default=Path("configs/tokenizer/gen00.json"))
        if command == "train":
            action.add_argument("--vocab-size", type=int, required=True)
            action.add_argument("--output", type=Path, required=True)
        if command == "evaluate":
            action.add_argument("--artifact", type=Path, required=True)
            action.add_argument("--split", choices=SPLITS, required=True)
    for command in ("encode", "decode"):
        action = sub.add_parser(command)
        action.add_argument("--artifact", type=Path, required=True)
        if command == "encode":
            action.add_argument("--boundaries", action="store_true")
    args = parser.parse_args()
    try:
        if args.command in ("encode", "decode"):
            model, _ = ByteLevelBPE.load(args.artifact)
            data = sys.stdin.buffer.read().decode("utf-8")
            if args.command == "decode":
                ids = json.loads(data)
                if not isinstance(ids, list):
                    raise ValueError("Decode expects a JSON array of token IDs")
                sys.stdout.buffer.write(model.decode(ids).encode("utf-8"))
                return 0
            evidence = model.encode(data, boundaries=args.boundaries)
        else:
            config = read_json(args.config)
            validate_config(config)
            os.environ["RAYON_NUM_THREADS"] = str(config["rayon_threads"])
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
            corpus = ApprovedCorpus(
                Path(config["dataset_path"]), Path(config["published_manifest"]), config
            )
            if args.command == "audit":
                evidence = corpus.audit_integrity()
            elif args.command == "train":
                evidence = train_tokenizer(corpus, config, args.vocab_size, args.output)
            else:
                model, metadata = ByteLevelBPE.load(args.artifact)
                evidence = evaluate(corpus, config, model, metadata, args.split)
        print(json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"Tokenizer: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
