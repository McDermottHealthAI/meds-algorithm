"""Install this repository's descriptor into a MEDS-DEV checkout.

A profile is registered at ``src/MEDS_DEV/models/<name>/<profile>/``: one folder per algorithm and one
subfolder per profile, each a MEDS-DEV model named by its path, ``<name>/<profile>``. The subfolder holds
the profile's ``model.yaml`` and ``requirements.txt`` (and ``predicates.yaml`` when the repository has one),
plus a starter ``README.md``; ``<name>/README.md`` lists the registered profiles. A README whose first line
is no longer the ``GENERATED`` marker was edited by hand and is never replaced.

By default ``requirements.txt`` installs this checkout in editable mode, to run it locally. With ``pin`` it
installs the released package instead (``<project name>==<version>``), which a pull request to MEDS-DEV needs:
nobody else can install a path on your machine.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tomllib
from pathlib import Path

import yaml

from ..artifacts.publication import staged_directory

NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]*"
MODELS_DIR = Path("src") / "MEDS_DEV" / "models"
#: The first line of the READMEs this module writes; a README without it was written or edited by hand.
GENERATED = "<!-- Written by meds-algorithm-add-to-meds-dev; remove this line to keep your edits. -->"


def model_name(name: str, profile: str) -> str:
    """The MEDS-DEV name of a registered profile: its path under ``src/MEDS_DEV/models``.

    Examples:
        >>> model_name("my-algorithm", "probe")
        'my-algorithm/probe'
    """
    return f"{name}/{profile}"


def released_requirement(repo: Path, version: str | None = None) -> str:
    """``<project name>==<version>`` from the repository's ``pyproject.toml``, or with the given version."""
    pyproject = repo / "pyproject.toml"
    if not pyproject.is_file():
        raise FileNotFoundError(f"{repo} has no pyproject.toml to read the package name from")
    project = tomllib.loads(pyproject.read_text()).get("project", {})
    package = project.get("name")
    if not package:
        raise ValueError(f"{pyproject} has no [project] name")
    version = version or project.get("version")
    if not version:
        raise ValueError(f"{pyproject} has no static [project] version; give the released version to --pin")
    return f"{package}=={version}"


def _requirements(source: Path, pinned: str | None) -> str:
    """The repository's requirements, with its own ``-e .`` replaced by ``pinned`` or this checkout's URL."""
    lines = (source / "requirements.txt").read_text().splitlines()
    if pinned and not any(line.strip() == "-e ." for line in lines):
        raise ValueError(f"{source / 'requirements.txt'} has no `-e .` line to replace with {pinned}")
    # A file URL needs no quoting: uv reads quotes in requirement files literally, and pip splits on spaces.
    own = pinned or f"-e {source.as_uri()}"
    return "\n".join(own if line.strip() == "-e ." else line for line in lines) + "\n"


def _profile_readme(name: str, profile: str, descriptor: Path, installs: str) -> str:
    loaded = yaml.safe_load(descriptor.read_text())
    metadata = loaded.get("metadata") if isinstance(loaded, dict) else None
    metadata = metadata if isinstance(metadata, dict) else {}
    parts = [
        GENERATED,
        "",
        f"# {metadata.get('display_name') or model_name(name, profile)}",
        "",
        f"The `{profile}` profile of [`{name}`](../README.md). It installs {installs}; its commands are in",
        "`model.yaml`.",
    ]
    if metadata.get("description"):
        parts += ["", str(metadata["description"]).strip()]
    links = metadata.get("links") or []
    if isinstance(links, list) and links:
        parts += ["", *[f"- <{link}>" for link in links]]
    return "\n".join(parts) + "\n"


def _family_readme(name: str, family: Path) -> str:
    profiles = sorted(p.parent.name for p in family.glob("*/model.yaml"))
    return (
        "\n".join(
            [
                GENERATED,
                "",
                f"# {name}",
                "",
                "Each folder is a MEDS-DEV model of its own, named by its path, run and ranked separately.",
                "",
                "| Model | Profile |",
                "| --- | --- |",
                *[f"| [`{model_name(name, p)}`]({p}/) | `{p}` |" for p in profiles],
            ]
        )
        + "\n"
    )


def _write_generated(path: Path, text: str) -> None:
    """Writes a README unless one written or edited by hand (without the ``GENERATED`` line) is there."""
    if path.exists() and not path.read_text().startswith(GENERATED):
        return
    path.write_text(text)


def register(
    repo: Path, meds_dev: Path, name: str, profile: str | None = None, pin: bool | str = False
) -> Path:
    """Registers a profile's descriptor in a MEDS-DEV checkout at ``src/MEDS_DEV/models/<name>/<profile>/``.

    Args:
        repo: The algorithm repository.
        meds_dev: The MEDS-DEV checkout.
        name: The algorithm's folder in MEDS-DEV.
        profile: The profile to register; optional when the repository has a single descriptor.
        pin: Install the released package rather than this checkout: ``True`` for the version in
            ``pyproject.toml``, or a version string.

    Returns:
        The registered folder. Its MEDS-DEV model name is ``model_name(name, profile)``.
    """
    source = repo.resolve()
    descriptors = {p.parent.name: p for p in (source / "algorithms").glob("*/model.yaml")}
    if profile is None:
        if len(descriptors) != 1:
            raise ValueError("Select --profile when the repository has several descriptors")
        profile = next(iter(descriptors))
    if profile not in descriptors:
        raise ValueError(f"No descriptor for {profile!r}; available: {sorted(descriptors)}")
    if not re.fullmatch(NAME_PATTERN, name):
        raise ValueError("name must be a single alphanumeric, underscore or hyphen identifier")
    models = meds_dev.resolve() / MODELS_DIR
    if not models.is_dir():
        raise FileNotFoundError(f"{meds_dev} has no src/MEDS_DEV/models directory")
    family = models / name
    if (family / "model.yaml").is_file():
        raise FileExistsError(
            f"{family} is a model itself; its profiles cannot be registered inside it. Choose another --name."
        )
    pinned = released_requirement(source, None if pin is True else str(pin)) if pin else None
    requirements = _requirements(source, pinned)
    installs = f"`{pinned}`" if pinned else "this checkout in editable mode (for local runs only)"
    target = family / profile
    with staged_directory(target) as staging:
        shutil.copy2(descriptors[profile], staging / "model.yaml")
        (staging / "requirements.txt").write_text(requirements)
        predicates = source / "predicates.yaml"
        if predicates.is_file():
            shutil.copy2(predicates, staging / "predicates.yaml")
        (staging / "README.md").write_text(_profile_readme(name, profile, descriptors[profile], installs))
    _write_generated(family / "README.md", _family_readme(name, family))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Register a profile's descriptor in a MEDS-DEV checkout, at "
            "src/MEDS_DEV/models/<name>/<profile>/ (MEDS-DEV model <name>/<profile>)."
        )
    )
    parser.add_argument("--meds-dev", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--name", required=True)
    parser.add_argument("--profile")
    parser.add_argument(
        "--pin",
        nargs="?",
        const=True,
        default=False,
        metavar="VERSION",
        help=(
            "Install the released package (<project name>==<version>, the version from pyproject.toml or "
            "VERSION) instead of this checkout in editable mode, as a pull request to MEDS-DEV needs."
        ),
    )
    args = parser.parse_args()
    target = register(args.repo, args.meds_dev, args.name, args.profile, args.pin)
    print(target)
    print(f"MEDS-DEV model: {model_name(args.name, target.name)}")
