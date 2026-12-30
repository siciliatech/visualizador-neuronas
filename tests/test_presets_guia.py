"""Los presets de la interfaz deben usar los prompts de la guía para docentes."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("activity", [1, 2, 3, 4, 5])
def test_preset_usa_el_prompt_de_la_guia(activity):
    guide = (ROOT / "docs" / "guia-docente.md").read_text(encoding="utf-8")
    section = guide.split(f"## Actividad {activity} ·", 1)[1].split("\n## ", 1)[0]
    expected = re.search(r"\*\*Prompt:\*\*[^`]*`([^`]+)`", section).group(1)

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    presets = html.split("const PRESETS = {", 1)[1].split("const GUIDES", 1)[0]
    actual = re.search(rf"act{activity}: \{{.*?prompt: '([^']*)'", presets, re.S).group(1)

    assert actual == expected
