"""Publication-ready Matplotlib themes and export helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib as mpl

from uniforecast.exceptions import DataValidationError


@dataclass(frozen=True)
class ThemeConfig:
    """Typography, figure geometry, and spine/grid configuration for publication plots."""

    name: str = "nature"
    figsize: tuple[float, float] = (7.2, 4.0)
    dpi: int = 150
    save_dpi: int = 300
    font_family: str = "DejaVu Sans"
    base_fontsize: float = 10.0
    title_fontsize: float = 11.5
    label_fontsize: float = 10.0
    tick_fontsize: float = 9.0
    legend_fontsize: float = 8.5
    grid_alpha: float = 0.25
    spine_linewidth: float = 0.8
    despine: bool = True

    def to_rc_params(self) -> dict[str, Any]:
        """Convert theme into Matplotlib rcParams dictionary."""
        return {
            "font.family": self.font_family,
            "font.size": self.base_fontsize,
            "axes.titlesize": self.title_fontsize,
            "axes.titleweight": "semibold",
            "axes.labelsize": self.label_fontsize,
            "xtick.labelsize": self.tick_fontsize,
            "ytick.labelsize": self.tick_fontsize,
            "legend.fontsize": self.legend_fontsize,
            "legend.frameon": False,
            "axes.linewidth": self.spine_linewidth,
            "axes.spines.top": not self.despine,
            "axes.spines.right": not self.despine,
            "axes.grid": True,
            "grid.alpha": self.grid_alpha,
            "grid.linestyle": "--",
            "figure.dpi": self.dpi,
            "savefig.dpi": self.save_dpi,
            "savefig.bbox": "tight",
        }

    def with_overrides(self, **kwargs: Any) -> ThemeConfig:
        """Return a new ThemeConfig with specified attributes overridden."""
        return replace(self, **kwargs)


BUILTIN_THEMES: dict[str, ThemeConfig] = {
    "nature": ThemeConfig(
        name="nature",
        figsize=(7.2, 4.0),
        base_fontsize=9.5,
        title_fontsize=11.0,
        label_fontsize=9.5,
        tick_fontsize=8.5,
        legend_fontsize=8.5,
    ),
    "ieee": ThemeConfig(
        name="ieee",
        figsize=(6.8, 3.8),
        font_family="DejaVu Serif",
        base_fontsize=9.0,
        title_fontsize=10.5,
        label_fontsize=9.0,
        tick_fontsize=8.0,
        legend_fontsize=8.0,
    ),
    "science": ThemeConfig(
        name="science",
        figsize=(7.5, 4.2),
        base_fontsize=10.0,
        title_fontsize=11.5,
        label_fontsize=10.0,
        tick_fontsize=9.0,
        legend_fontsize=8.5,
    ),
    "presentation": ThemeConfig(
        name="presentation",
        figsize=(9.5, 5.2),
        base_fontsize=12.5,
        title_fontsize=14.5,
        label_fontsize=12.5,
        tick_fontsize=11.0,
        legend_fontsize=11.0,
        spine_linewidth=1.1,
    ),
    "minimal": ThemeConfig(
        name="minimal",
        figsize=(7.0, 3.8),
        grid_alpha=0.15,
        despine=True,
    ),
}

_ACTIVE_THEME: ThemeConfig = BUILTIN_THEMES["nature"]


def get_theme(theme: str | ThemeConfig | None = None) -> ThemeConfig:
    """Resolve a theme name or return the currently active ThemeConfig."""
    if theme is None:
        return _ACTIVE_THEME
    if isinstance(theme, ThemeConfig):
        return theme
    key = theme.lower()
    if key not in BUILTIN_THEMES:
        raise DataValidationError(f"Unknown theme '{theme}'. Available: {sorted(BUILTIN_THEMES)}.")
    return BUILTIN_THEMES[key]


def set_theme(theme: str | ThemeConfig = "nature") -> ThemeConfig:
    """Set the active global uniforecast plotting theme and apply Matplotlib rcParams."""
    global _ACTIVE_THEME
    cfg = get_theme(theme)
    _ACTIVE_THEME = cfg
    rc: Any = cfg.to_rc_params()
    mpl.rcParams.update(rc)
    return cfg


@contextmanager
def use_theme(theme: str | ThemeConfig = "nature") -> Iterator[ThemeConfig]:
    """Context manager applying a publication theme temporarily without global side effects."""
    cfg = get_theme(theme)
    rc: Any = cfg.to_rc_params()
    with mpl.rc_context(rc=rc):
        yield cfg


def apply_axes_style(ax: Any, theme: ThemeConfig) -> None:
    """Apply clean publication styling to an existing Matplotlib Axes."""
    if theme.despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(theme.spine_linewidth)
    ax.spines["bottom"].set_linewidth(theme.spine_linewidth)
    ax.grid(True, alpha=theme.grid_alpha, linestyle="--", linewidth=0.6)
    ax.tick_params(labelsize=theme.tick_fontsize)


def save_publication_figure(
    fig: Any,
    path: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
    transparent: bool = False,
) -> list[Path]:
    """Export a Matplotlib Figure at publication resolution to one or more formats."""
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    # If path already ends with a suffix and formats is default ('png',), respect explicit suffix
    if base.suffix and tuple(formats) == ("png",):
        fig.savefig(base, dpi=dpi, bbox_inches="tight", transparent=transparent)
        saved.append(base)
        return saved

    stem = base.with_suffix("")
    for fmt in formats:
        ext = fmt.lstrip(".")
        out_path = Path(f"{stem}.{ext}")
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", transparent=transparent)
        saved.append(out_path)
    return saved
