"""Keep the searchable environment guide in sync with the shipped template."""

from html.parser import HTMLParser
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


class ParameterCatalog(HTMLParser):
    """Read the parameter names, values and active or optional labels."""

    def __init__(self):
        super().__init__()
        self.entries = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "data-env-name" in attributes:
            name = attributes["data-env-name"]
            assert name == attributes["id"]
            assert name not in self.entries
            self.entries[name] = (
                attributes["data-env-state"],
                attributes["data-env-value"],
            )


def test_parameter_catalog_matches_template():
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    expected = {}
    for line in template.splitlines():
        match = re.fullmatch(r"(# *)?([A-Z][A-Z_0-9]*)=(.*)", line)
        if match:
            comment, name, value = match.groups()
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
            if comment:
                # A commented illustration must not override an active assignment.
                expected.setdefault(name, ("optional", value))
            else:
                expected[name] = ("active", value)

    html = (ROOT / "guide/environment.html").read_text(encoding="utf-8")
    catalog = ParameterCatalog()
    catalog.feed(html)
    assert catalog.entries == expected
    assert f"{len(expected)} parameters," in html
    assert f'role="status">{len(expected)} settings' in html
