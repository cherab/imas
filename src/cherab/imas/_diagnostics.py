"""Console reporting for data loaders."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.text import Text

if TYPE_CHECKING:
    from .ids.common.species import SpeciesData

_console = Console()


def print_warning(source: str, message: str) -> None:
    """Print a loader warning to standard output."""
    _console.print(
        Text.assemble(("WARNING", "bold yellow"), f"  {source}: {message}"),
        soft_wrap=True,
    )


class LoadReport:
    """Collect diagnostics for one region of a plasma load."""

    def __init__(self, region: str) -> None:
        self.region = region
        self.time: float | None = None
        self._warnings: dict[str, None] = {}
        self._species: dict[str, list[str]] = {}
        self._details: dict[str, str] = {}

    def warn(self, message: str) -> None:
        self._warnings[" ".join(message.split())] = None

    def warn_species(self, message: str, species: SpeciesData | None, *, detail: str = "") -> None:
        """Record a species warning whose message has a placeholder for the count."""
        label = species.compact_label() if species is not None else "Unknown"
        self._species.setdefault(message, []).append(label)
        if detail:
            self._details.setdefault(message, " ".join(detail.split()))

    def print_warnings(self) -> None:
        """Print each warning once, listing the species affected by each reason."""
        for message in self._warnings:
            print_warning(self.region, message)
        for message, labels in self._species.items():
            names = ", ".join(sorted(set(labels)))
            count = len(labels)
            summary = f"{message.format(count, plural='' if count == 1 else 's')} ({names})"
            if detail := self._details.get(message):
                summary += f". Example error: {detail}"
            print_warning(self.region, summary)


def print_load_summary(*reports: LoadReport) -> None:
    """Print the regions and actual times of the profiles used to create the plasma."""
    loaded = [report for report in reports if report.time is not None]
    regions = " + ".join(report.region.lower() for report in loaded)
    if len(loaded) == 1:
        regions += " only"
    times = ", ".join(f"{report.region.lower()} {report.time:.9g} s" for report in loaded)
    _console.print(f"Loaded {regions} plasma ({times})", soft_wrap=True)
    for report in reports:
        report.print_warnings()
