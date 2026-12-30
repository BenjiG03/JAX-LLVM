"""The documentation is complete and agrees with the code."""

import re
import tomllib
from pathlib import Path

import pytest
from pydantic import ByteSize, TypeAdapter

from jax_llvm.settings import PREFIX, SWITCH, Settings

REPOSITORY = Path(__file__).resolve().parents[1]
DOCUMENTATION = REPOSITORY / "docs"
if not DOCUMENTATION.exists():
    pytest.skip("source distributions do not contain the documentation", allow_module_level=True)

PROJECT = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())
WEBSITE = PROJECT["project"]["urls"]["Repository"] + "/blob/main/"  # PyPI shows the README without the other files
DOCUMENTS = [REPOSITORY / "README.md", *sorted(DOCUMENTATION.glob("*.md"))]


@pytest.mark.parametrize("field", sorted(Settings.model_fields))
def test_options_are_documented(field):
    variable = SWITCH if field == "enabled" else PREFIX + field.upper()
    row = re.search(rf"^\| `{variable}` \| (.*?) \|", (DOCUMENTATION / "options.md").read_text(), re.MULTILINE)
    assert row, "the first table with this variable should contain its default"
    documented, default = row.group(1).strip("`"), Settings.model_fields[field].default
    if isinstance(default, ByteSize):
        assert TypeAdapter(ByteSize).validate_python(documented) == default
    elif isinstance(default, (bool, float)):
        assert float(documented) == default


def _anchors(document: Path) -> set[str]:
    headings = re.findall(r"^#+ (.*)$", document.read_text(), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


def test_links_of_the_readme_work_on_pypi():
    assert re.findall(r"\]\((?!https://)([^)]+)\)", (REPOSITORY / "README.md").read_text()) == []


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_links_lead_somewhere(document):
    for link in re.findall(rf"\]\(((?:{re.escape(WEBSITE)}|(?!https?://))[^)]+)\)", document.read_text()):
        path, _, anchor = link.partition("#")
        if path.startswith(WEBSITE):
            target = REPOSITORY / path.removeprefix(WEBSITE)
        else:
            target = (document.parent / path).resolve() if path else document
        assert target.exists(), link
        assert not anchor or anchor in _anchors(target), link


def test_conda_package_has_the_same_version_and_dependencies():
    recipe = (REPOSITORY / "packaging" / "conda" / "recipe.yaml").read_text()
    assert f'version: "{PROJECT["project"]["version"]}"' in recipe
    run = recipe.partition("  run:")[2].partition("\ntests:")[0]
    listed = {entry.replace(" ", "") for entry in re.findall(r"^    - (.*)$", run, re.MULTILINE)}
    # The recipe is only used for Linux.
    required = {entry for entry in PROJECT["project"]["dependencies"] if "sys_platform == 'win32'" not in entry}
    assert listed - {"python>=${{python_min}}"} == required
