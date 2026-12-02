"""Command-line interface for the bilingual Data Engine."""

import argparse
import heapq
import json
import logging
import sys
from pathlib import Path

from .acquisition import read_json, registry
from .catalog import stable_seed
from .pipeline import build, load_config
from .storage import SPLITS, audit_near_duplicates, documents, validate

LOG = logging.getLogger(__name__)


def output(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def sample(dataset, split, limit, seed, preview, language):
    columns = ["document_id", "source_url", "language", "normalized_size_bytes", "source_shard"]
    if preview:
        columns.append("text")
    for lang in (language,) if language else ("en", "es"):
        rows = documents(dataset, split, language=lang, columns=columns)
        if preview:
            # Strip unneeded text before the bounded heap retains a sampled document.
            rows = ({**row, "text": row["text"][:120]} for row in rows)
        yield from heapq.nsmallest(
            limit, rows, key=lambda row: stable_seed(seed, row["document_id"])
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/data-engine"))
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("sources", "inspect-source", "build", "resume"):
        action = sub.add_parser(command)
        action.add_argument("--config", type=Path, default=Path("configs/data/gen00.json"))
        action.add_argument("--pilot", action="store_true", help="Use the 5–10 MB experiment plan")
        if command == "inspect-source":
            action.add_argument("source_id")
        if command == "build":
            action.add_argument("--dry-run", action="store_true")
    for command in ("validate", "stats", "sample"):
        action = sub.add_parser(command)
        action.add_argument("dataset", type=Path)
        if command == "validate":
            action.add_argument("--near", action="store_true", help="Recheck near duplicates")
        if command == "sample":
            action.add_argument("--split", choices=SPLITS, default="train")
            action.add_argument("--language", choices=("en", "es"))
            action.add_argument("--per-language", type=int, choices=range(1, 21), default=3)
            action.add_argument("--seed", type=int, default=20261202)
            action.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command in ("sources", "inspect-source", "build", "resume"):
            config = load_config(args.config, args.pilot)
            if args.command == "sources":
                output(config["sources"])
            elif args.command == "inspect-source":
                matches = [
                    entry for entry in registry(config) if entry["source_id"] == args.source_id
                ]
                if not matches:
                    raise ValueError("Unknown source ID")
                output(matches)
            elif args.command == "build" and args.dry_run:
                output(
                    {
                        "dataset": config["dataset_id"],
                        "shards": list(registry(config)),
                        "compressed_input_bytes": sum(entry["size"] for entry in registry(config)),
                        "clean_target_bytes": 2 * config["target_bytes_per_language"],
                        "transfer_limit_bytes": config["transfer_limit_bytes"],
                        "storage_limit_bytes": config["storage_limit_bytes"],
                    }
                )
            else:
                output(build(args.root, config, resume=args.command == "resume"))
        elif args.command == "validate":
            result = validate(args.dataset)
            if args.near:
                result["near_duplicate_audit"] = audit_near_duplicates(args.dataset)
            output(result)
        elif args.command == "stats":
            output(read_json(args.dataset / "statistics.json"))
        else:
            output(
                list(
                    sample(
                        args.dataset,
                        args.split,
                        args.per_language,
                        args.seed,
                        args.preview,
                        args.language,
                    )
                )
            )
        return 0
    except KeyboardInterrupt:
        LOG.error("Interrupted; resume from the saved checkpoint")
        return 130
    except (OSError, ValueError, KeyError, TypeError) as error:
        message = str(error)
        # Signed URLs and input document content should never appear in error logs.
        if "http://" in message or "https://" in message:
            message = type(error).__name__
        LOG.error("Data Engine failed: %s", message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
