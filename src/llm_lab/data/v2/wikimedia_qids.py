"""Stream Wikidata identifiers from Wikimedia page_props SQL dumps as plain data."""

import gzip
import hashlib
import re

INSERT = b"INSERT INTO `page_props` VALUES "
SIZE_LIMIT = 4 * 1024**2
WIKIBASE_ITEM = re.compile(rb"\(([1-9][0-9]*),'wikibase_item','(Q[1-9][0-9]*)',(?:NULL|[0-9]+)\)")


def verify_publisher_archive(path, source):
    if path.stat().st_size != source["size"]:
        raise ValueError("Wikimedia metadata size differs")
    with path.open("rb") as raw:
        sha1 = hashlib.file_digest(raw, "sha1").hexdigest()
        raw.seek(0)
        md5 = hashlib.file_digest(raw, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if sha1 != source["sha1"] or md5 != source["md5"]:
        raise ValueError("Wikimedia metadata checksum differs")


def qid_rows(path, max_expanded):
    expanded = inserts = 0
    with gzip.open(path, "rb") as dump:
        while line := dump.readline(SIZE_LIMIT + 1):
            expanded += len(line)
            if len(line) > SIZE_LIMIT or expanded > max_expanded:
                raise ValueError("Wikimedia metadata decompression limit exceeded")
            if not line.startswith(INSERT):
                continue
            inserts += 1
            for page_id, qid in WIKIBASE_ITEM.findall(line):
                yield int(page_id), qid.decode("ascii")
    if not inserts:
        raise ValueError("No page_props inserts were found")
