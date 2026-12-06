"""Outbound client identification without personal data.

The default names only the project's software. Providers whose published policy asks for a way to
reach the operator are refused until the owner supplies a contact of their choosing in
LLM_LAB_CONTACT; nothing is inferred from the account, the repository or the machine.
"""

import os
import re

CONTACT_VARIABLE = "LLM_LAB_CONTACT"
PURPOSE = "non-commercial research; metered robot"
# Wikimedia's user-agent policy asks every automated client for contact information.
CONTACT_REQUIRED = ("wikimedia.org", "wikipedia.org", "wikisource.org", "wikibooks.org",
                    "wikidata.org")


def needs_contact(host):
    return any(host == name or host.endswith("." + name) for name in CONTACT_REQUIRED)


def user_agent(product, host="", environ=None):
    contact = (os.environ if environ is None else environ).get(CONTACT_VARIABLE, "").strip()
    if contact and not re.fullmatch(r"[\x20-\x7e]{3,120}", contact):
        raise ValueError(f"{CONTACT_VARIABLE} must be a short printable ASCII string")
    if not needs_contact(host):
        return f"{product} ({PURPOSE})"
    if not contact:
        raise ValueError(f"{host} requires a contact; the owner must set {CONTACT_VARIABLE}")
    return f"{product} ({PURPOSE}; contact: {contact})"
