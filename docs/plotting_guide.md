# Publication Plotting Guide

All plots in `uniforecast.plotting` are color-blind-safe by default (`okabe_ito`, `tol_bright`, `tol_muted`, `tol_high_contrast`, `ibm_cb`, `cividis`, `viridis`) and support redundant linestyle + marker encoding so figures remain clear in grayscale print.

## Customizing Palettes with `PaletteAdapter`

```python
from uniforecast import get_palette, plot_forecast, save_publication_figure

palette = get_palette("okabe_ito").with_overrides(
    actual_color="#000000",
    label_overrides={"HistGB(pooled_direct)": "#0072B2"},
)

fig, ax = plot_forecast(
    forecasts,
    history=train_ds,
    actuals=test_ds,
    palette=palette,
    theme="nature",
    annotate_peaks=True,
)
save_publication_figure(fig, "figures/forecast_comparison", formats=("png", "pdf"), dpi=300)
```
