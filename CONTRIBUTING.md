# Contributing to `uniforecast`

Thank you for considering contributing to `uniforecast`! We welcome bug reports, documentation improvements, new metrics, new calibration methods, and adapters for modern forecasting libraries.

## Development Setup

We use `uv` for deterministic dependency and environment management:

```bash
git clone https://github.com/Theivaprakasham/uniforecast.git
cd uniforecast
uv sync --group dev --extra gbdt --extra torch
```

## Verification Checks

Before opening a pull request, ensure all checks pass:

```bash
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src/uniforecast
uv run --extra gbdt --extra torch pytest --cov=uniforecast -v
```

## Adding a New Model or Adapter

1. Subclass `BaseForecaster` in the appropriate subpackage (`statistical/`, `ml/`, `dl/`, `foundation/`, `ensemble/`).
2. Declare accurate `capabilities: ModelCapabilities` (supported covariates, multivariate support, probabilistic output, etc.).
3. Register the model via `@register_model("my_model")` or `ModelRegistry.register(...)`.
4. Keep optional dependencies lazy-imported inside `_fit` / `_predict` via `uniforecast._compat.require_optional_dependency` so core installation stays lightweight.
5. Add unit tests (using mock backends for heavy external dependencies) and docstrings.

## Pull Request Process

- Keep PRs focused and well-tested.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md).
