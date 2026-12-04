"""Bind corpus weight updates to a reviewed authorization record."""

import hashlib
import json
import secrets

from .config import ROOT


def require_corpus_authorization(manifest, receipt):
    if manifest["kind"] != "corpus":
        return
    registry = json.loads((ROOT / "configs/train/corpus-authorizations.json").read_text())
    if registry["schema"] != 1:
        raise ValueError("Unknown corpus authorization registry schema")
    dataset_id = manifest.get("provenance", {}).get("dataset_id")
    for record in registry["authorizations"]:
        if record["scope"] != {"action": "weight-update", "dataset_id": dataset_id}:
            continue
        frozen = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(frozen).hexdigest()
        if isinstance(receipt, str) and (
            secrets.compare_digest(receipt.encode(), digest.encode())
            or receipt == record.get("legacy_receipt")
        ):
            return
    raise ValueError(
        "Weight updates on corpus data are not authorized. "
        "An approved dataset-specific --authorize-corpus-training receipt is required"
    )


def require_published_code():
    """Accept a clean checkout only if its HEAD is reachable from public main."""
    import subprocess

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, timeout=15
        ).stdout.strip()

    try:
        if git("status", "--porcelain"):
            raise ValueError("A corpus run requires a clean, published checkout")
        url = git("remote", "get-url", "origin")
        if url not in {
            "https://github.com/AlejandroSilvaMendez/llm-research-lab.git",
            "git@github.com:AlejandroSilvaMendez/llm-research-lab.git",
        }:
            raise ValueError("A corpus run requires the approved repository")
        remote = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()
        if len(remote) != 2 or remote[1] != "refs/heads/main":
            raise ValueError("A corpus run requires a verified public main")
        git("merge-base", "--is-ancestor", "HEAD", remote[0])
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Could not verify that this corpus runner is published on main") from error
