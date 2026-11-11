"""Installed-version lookup for the CSV provenance columns."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version


def installed_version(distribution: str) -> str:
    """Installed version of a distribution for CSV provenance, or "unknown"."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"
