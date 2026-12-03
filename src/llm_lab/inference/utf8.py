"""Incremental reconstruction of text from byte-level BPE tokens.

A token is a byte string that may end in the middle of a character. Bytes are fed to an
incremental UTF-8 decoder, which emits only complete characters. Bytes that can never form a
character, and an incomplete character left at the end of a generation, become U+FFFD. The
model is not guaranteed to produce valid UTF-8.
"""

import codecs

from llm_lab.tokenizer.core import CONTROL_IDS

REPLACEMENT = "�"


def byte_alphabet():
    """Inverse of the GPT-2 byte-to-character table used by the ByteLevel pre-tokenizer."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(value): value for value in printable}
    offset = 0
    for value in range(256):
        if value not in printable:
            table[chr(256 + offset)] = value
            offset += 1
    return table


def token_bytes(tokenizer):
    """Bytes of every vocabulary ID. Control tokens carry no text."""
    table = byte_alphabet()
    raw = tokenizer._tokenizer
    result = []
    for index in range(tokenizer.vocab_size):
        if index in CONTROL_IDS:
            result.append(b"")
        else:
            result.append(bytes(table[character] for character in raw.id_to_token(index)))
    return result


class Utf8Stream:
    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, data):
        """Characters completed by `data`; may be empty while bytes are pending."""
        return self._decoder.decode(data)

    @property
    def pending(self):
        return len(self._decoder.getstate()[0])

    def finish(self):
        """Flush at the end of a generation: an incomplete character becomes U+FFFD."""
        return self._decoder.decode(b"", final=True)
