# Contributing to Mouse Gym

Mouse Gym is actively developed and contributions are very welcome — whether that's bug reports, wrappers, or documentation improvements.

## Ways to contribute

- **Bug reports** — open a GitHub issue with a minimal reproduction and the full error traceback.
- **Feature requests** — open an issue describing the use case. If you have a design idea, sketching it out in the issue first helps align before writing code.
- **Pull requests** — see the workflow below.
- **Documentation** — edits to the README or example notebooks are welcome.

## Development setup

```bash
# Clone and create a standard Python 3.15 virtual environment (via uv)
git clone https://github.com/micahr234/mouse-gym.git
cd mouse-gym
source install.sh
```

This installs the package in editable mode with the `dev` and `all` extras (`all` bundles `examples`, including Jupyter). Activate with `source .venv/bin/activate`. The install uses standard CPython (`3.15`). `GroupEnv(num_workers>0)` runs persistent spawned processes with shared-memory payloads.

If you edit notebooks with a different tool (browser Jupyter, `nbconvert`, scripts), clear outputs before committing, e.g. `jupyter nbconvert --clear-output --inplace examples/*.ipynb`.

## Pull request workflow

1. Fork the repository and create a branch from `main`.
2. Make your changes. Keep commits focused — one logical change per commit.
3. Before opening a PR, run:
   ```bash
   pyright
   pytest
   ```
   CI runs the same two checks (plus a wheel/sdist build) on every pull request and on pushes to `main`.
4. Open a pull request against `main` with a clear description of what changed and why.

Tests live under [`tests/`](tests/):

- `test_smoke.py` — core rollout protocol (CartPole, custom `env_fn`, info passthrough, separate tracker integration)
- `test_process.py` — process isolation, local factories, shared-memory resizing/lifetimes, remote errors, and cleanup
- `test_tracker.py` — ordinary and repeated rollout boundaries, counters, and completed summaries

If you add a new feature, add or extend a test under [`tests/`](tests/) and/or a notebook under [`examples/`](examples/).

## Code style

- Standard Python 3.15+, type-annotated throughout.
- Follow the existing patterns: config in `config.py`, build in `build.py`, formatting in `format.py`, standalone tracking in `tracker.py`, public API in `__init__.py`. Third-party envs and Gymnasium wrappers are built by users via `env_fn` rather than bundled integrations. Implementation details belong in code comments and docstrings.
- Avoid silent fallbacks — if a precondition isn't met, raise a clear error.
- Comments should explain *why*, not *what*.

## GitHub releases

Releases are identified by annotated GitHub tags. This repository does not
publish packages to PyPI.

1. Update `version` in `pyproject.toml` and the release notes in `CHANGELOG.md`.
2. Run the project checks, build the distributions, and validate their metadata.
3. Commit and push the reviewed changes to `main`.
4. Create and push an annotated tag matching the package version (`vX.Y.Z`).

Install a release from its GitHub tag, or clone the repository and use its
installation script for development.

## Questions

Open a GitHub Discussion or issue.
