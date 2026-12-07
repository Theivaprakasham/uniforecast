"""Color-blind-safe palettes and composable PaletteAdapter for publication graphics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from matplotlib.colors import LinearSegmentedColormap

from uniforecast.exceptions import DataValidationError

# Verified color-vision-deficiency-safe palettes
BUILTIN_PALETTES: dict[str, list[str]] = {
    # Okabe & Ito (2008) — gold standard for deuteranopia/protanopia/tritanopia
    "okabe_ito": [
        "#0072B2",  # Blue
        "#D55E00",  # Vermilion
        "#009E73",  # Bluish green
        "#CC79A7",  # Reddish purple
        "#E69F00",  # Orange
        "#56B4E9",  # Sky blue
        "#F0E442",  # Yellow
        "#000000",  # Black
    ],
    # Paul Tol Bright
    "tol_bright": [
        "#4477AA",
        "#EE6677",
        "#228833",
        "#CCBB44",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    ],
    # Paul Tol Muted
    "tol_muted": [
        "#332288",
        "#88CCEE",
        "#44AA99",
        "#117733",
        "#999933",
        "#DDCC77",
        "#CC6677",
        "#882255",
        "#AA4499",
    ],
    # Paul Tol High Contrast (best for grayscale & severe CVD)
    "tol_high_contrast": [
        "#004488",
        "#DDAA33",
        "#BB5566",
        "#000000",
    ],
    # IBM Carbon color-blind safe
    "ibm_cb": [
        "#648FFF",
        "#DC267F",
        "#FFB000",
        "#785EF0",
        "#FE6100",
    ],
    # Perceptually uniform CVD-safe sequential palettes sampled cleanly
    "cividis": [
        "#00224E",
        "#2A3F6C",
        "#575D6D",
        "#7D7C78",
        "#A59C74",
        "#D2BE64",
        "#FEE838",
    ],
    "viridis": [
        "#440154",
        "#414487",
        "#2A788E",
        "#22A884",
        "#7AD151",
        "#FDE725",
    ],
}

_CUSTOM_PALETTES: dict[str, list[str]] = {}

DEFAULT_LINESTYLES: tuple[Any, ...] = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1)))
DEFAULT_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")


@dataclass(frozen=True)
class SeriesStyle:
    """Visual style with redundant color + linestyle + marker encoding."""

    color: str
    linestyle: str = "-"
    marker: str = "o"
    linewidth: float = 1.8
    alpha: float = 0.95


@dataclass(frozen=True)
class PaletteAdapter:
    """Composable adapter mapping model/series indices or names to CVD-safe styles."""

    name: str
    colors: tuple[str, ...]
    linestyles: tuple[Any, ...] = DEFAULT_LINESTYLES
    markers: tuple[str, ...] = DEFAULT_MARKERS
    actual_color: str = "#1A1A1A"
    history_color: str = "#4D4D4D"
    interval_alpha_base: float = 0.22
    label_overrides: dict[str, str] = field(default_factory=dict)

    def color_for(self, index: int, label: str | None = None) -> str:
        """Return hex color for a series index or explicit label override."""
        if label is not None and label in self.label_overrides:
            return self.label_overrides[label]
        return self.colors[index % len(self.colors)]

    def style_for(
        self,
        index: int,
        *,
        label: str | None = None,
        linewidth: float = 1.8,
        alpha: float = 0.95,
        redundant: bool = True,
    ) -> SeriesStyle:
        """Return full SeriesStyle with optional linestyle/marker redundancy for grayscale safety."""
        color = self.color_for(index, label=label)
        ls = self.linestyles[index % len(self.linestyles)] if redundant else "-"
        mk = self.markers[index % len(self.markers)] if redundant else "o"
        return SeriesStyle(
            color=color,
            linestyle=ls,
            marker=mk,
            linewidth=linewidth,
            alpha=alpha,
        )

    def with_overrides(
        self,
        *,
        actual_color: str | None = None,
        history_color: str | None = None,
        colors: Sequence[str] | None = None,
        label_overrides: dict[str, str] | None = None,
    ) -> PaletteAdapter:
        """Return a new PaletteAdapter with customized color overrides."""
        merged_labels = {**self.label_overrides, **(label_overrides or {})}
        return replace(
            self,
            colors=tuple(colors) if colors is not None else self.colors,
            actual_color=actual_color if actual_color is not None else self.actual_color,
            history_color=history_color if history_color is not None else self.history_color,
            label_overrides=merged_labels,
        )

    def subset(self, n: int) -> list[str]:
        """Return ``n`` colors cycling cleanly if ``n > len(colors)``."""
        return [self.colors[i % len(self.colors)] for i in range(n)]

    def as_cmap(self, name: str | None = None) -> LinearSegmentedColormap:
        """Convert palette colors into a continuous Matplotlib colormap."""
        return LinearSegmentedColormap.from_list(name or f"{self.name}_cmap", list(self.colors))


def register_palette(name: str, colors: Sequence[str]) -> None:
    """Register a custom color-blind-safe palette globally."""
    if not colors:
        raise DataValidationError("Palette `colors` must not be empty.")
    _CUSTOM_PALETTES[name.lower()] = list(colors)


def list_palettes() -> list[str]:
    """Return all available palette names."""
    return sorted({*BUILTIN_PALETTES.keys(), *_CUSTOM_PALETTES.keys()})


def get_palette(palette: str | PaletteAdapter = "okabe_ito") -> PaletteAdapter:
    """Resolve a palette name or pass through an existing PaletteAdapter."""
    if isinstance(palette, PaletteAdapter):
        return palette
    key = palette.lower()
    if key in _CUSTOM_PALETTES:
        colors = tuple(_CUSTOM_PALETTES[key])
    elif key in BUILTIN_PALETTES:
        colors = tuple(BUILTIN_PALETTES[key])
    else:
        raise DataValidationError(f"Unknown palette '{palette}'. Available: {list_palettes()}.")
    return PaletteAdapter(name=key, colors=colors)
