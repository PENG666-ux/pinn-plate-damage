"""Keep manuscript provenance and public examples verifiable offline."""

import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from src.settings import resolve_settings


ROOT = Path(__file__).resolve().parents[1]


def test_archived_figure_hashes():
    manifest = json.loads((ROOT / "docs/figures/manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["figures"]:
        assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["asset_sha256"]


@pytest.mark.parametrize("name", ["architecture", "workflow"])
def test_svg_descriptions(name):
    root = ElementTree.parse(ROOT / f"docs/figures/{name}.svg").getroot()
    assert root.attrib["role"] == "img"
    for identifier in root.attrib["aria-labelledby"].split():
        assert root.find(f"./*[@id='{identifier}']").text


@pytest.mark.parametrize("name", ["example", "tiny", "mode"])
def test_example_configurations(name):
    settings = resolve_settings(ROOT / f"configs/{name}.json")
    assert settings.S2_EARLY_PHASE < settings.S2_EPOCHS
