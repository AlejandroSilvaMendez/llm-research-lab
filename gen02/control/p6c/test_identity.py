"""No unauthorized personal identifier may leave through this project's HTTP clients. No network."""
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
SCANNED = [ROOT / "acquisition", ROOT / "code/src", ROOT / "code/scripts"]
# Repository pin of the publication gate: compared with the local git remote, never sent to a provider.
ALLOWED = {"code/src/llm_lab/train/authorization.py"}
PERSONAL = re.compile(r"github\.com[/:](?!\{)[A-Za-z0-9-]+|mailto:|[\w.+-]+@(?!github\.com)[\w-]+\.[a-z]{2,}")
OUTBOUND = re.compile(r"(?i)user[-_ ]?agent|\bCONTACT\s*=")


def sources():
    for base in SCANNED:
        yield from sorted(base.rglob("*.py"))


def senders():
    """Files that build HTTP requests or declare an outbound identifier."""
    return [p for p in sources() if OUTBOUND.search(p.read_text("utf-8"))]


def test_files_that_identify_a_client_hold_no_personal_identifier():
    found = {}
    for path in senders():
        name = str(path.relative_to(ROOT))
        text = path.read_text("utf-8")
        hits = PERSONAL.findall(text)
        if Path.home().name.casefold() in text.casefold():
            hits.append("local account name")
        if hits and name not in ALLOWED:
            found[name] = len(hits)
    assert senders() and not found, found


def test_the_scan_detects_an_injected_identifier():
    for sample in ('USER_AGENT = "x (+https://github.com/someone/project)"',
                   'CONTACT = "person@example.org"', 'ua = "x mailto:a"'):
        assert PERSONAL.search(sample)


def test_user_agent_is_generic_and_contact_providers_fail_closed():
    import identity
    plain = identity.user_agent("P/1", "gutenberg.pglaf.org", {})
    assert not PERSONAL.search(plain) and "http" not in plain
    with pytest.raises(ValueError):
        identity.user_agent("P/1", "es.wikisource.org", {})
    chosen = identity.user_agent("P/1", "es.wikisource.org", {"LLM_LAB_CONTACT": "owner-chosen-contact"})
    assert "owner-chosen-contact" in chosen
    with pytest.raises(ValueError):
        identity.user_agent("P/1", "dumps.wikimedia.org", {"LLM_LAB_CONTACT": "bad\nvalue"})


class Seen(Exception):
    pass


class Opener:
    def __init__(self):
        self.agents = []

    def open(self, request, timeout):
        self.agents.append(request.get_header("User-agent"))
        raise Seen()


def test_acquisition_copy_sends_the_generic_identifier(tmp_path, monkeypatch):
    import acquire_net
    assert Path(acquire_net.__file__).parent == ROOT / "acquisition"
    monkeypatch.delenv("LLM_LAB_CONTACT", raising=False)
    (tmp_path / "phase-start").write_text("4000000000")
    opener = Opener()
    net = acquire_net.Transfer(root=tmp_path, opener=opener)
    with pytest.raises(Seen):
        net.fetch("https://gutenberg.pglaf.org/robots.txt", source="s", kind="k", maximum=10)
    with pytest.raises(ValueError, match="requires a contact"):
        net.fetch("https://es.wikisource.org/x", source="s", kind="k", maximum=10)
    net.close()
    assert opener.agents == ["LLMResearchLab-corpus/1.1 (non-commercial research; metered robot)"]


def test_engine_copy_sends_the_generic_identifier(tmp_path):
    from llm_lab.data.v2 import g11_transfer
    assert Path(g11_transfer.__file__).is_relative_to(ROOT / "code")
    assert not PERSONAL.search(g11_transfer.USER_AGENT) and "http" not in g11_transfer.USER_AGENT
