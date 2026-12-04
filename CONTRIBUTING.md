# Contributing

This repository develops a small, reproducible local language-model stack. Read the [project status](PROJECT_STATUS.md) and [roadmap](ROADMAP.md) before changing a research workflow. Use [Installation](docs/installation.md) for the CPU contributor environment and consult the [Code of Conduct](CODE_OF_CONDUCT.md).

## Propose a change

1. Use an issue to describe a bug or proposal. Include the affected component, expected behavior, and a minimal reproduction using synthetic input.
2. Keep the change focused. Update relevant tests, documentation, and the changelog for behavior changes. Record substantial design choices in an ADR.
3. Report the commands and outcomes of your local checks. Describe the backend and its versions when a claim depends on it, and distinguish measurements from estimates.
4. Explain the source and terms of any material that you did not create. Include the applicable attribution and notices for compatible third-party material. Submit only work you have permission to contribute under the project's [license](LICENSE) or under the compatible terms you identify. Preserve existing attributions and third-party terms.

## Check your commit identity

Before committing from a fresh clone or WSL, check the identity Git will record:

```bash
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

Configure your own name and a verified GitHub email, or use the exact
`noreply` address shown in [GitHub email settings](https://github.com/settings/emails)
to keep your personal address out of the public history. Set these values per
repository with `git config --local user.name` and `git config --local user.email`.
The account that pushes a commit and the author recorded in it are separate.
When a person and automation use the same clone, give automation an explicit
identity and preserve the actual author and existing attributions.

## Check a change

From the repository root, activate the [CPU environment](docs/installation.md) and run Ruff, pytest, and the data-script unit tests.

```bash
export PYTHONPATH="$PWD/src"
python -m ruff check .
python -m pytest -q
python -m unittest discover -s scripts/data
```

Use fixtures that are safe to share. Keep credentials, personal paths, corpus text, held-out material, checkpoints, and raw experiment logs out of commits, issues, and attachments. For sensitive findings, follow the [Security Policy](SECURITY.md).

The local research environment has separate [handoff](docs/communication/AGENT_HANDOFF.md) and [synchronization](docs/communication/SYNC.md) rules. Active experiments use their own checkout and operating procedures.
