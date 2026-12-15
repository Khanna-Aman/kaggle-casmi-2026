# Contributing

This repository documents a completed Kaggle competition (**Enveda CASMI 2026**) along with reusable MS/MS evaluation, cleavage scoring, consensus gating, and shake-up analysis utilities.

Bug fixes, unit test improvements, and documentation clarifications are welcome via pull request:

1. Create a virtual environment and install CI dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-ci.txt
   pip install --no-deps -e .
   ```
2. Ensure linting, type checking, and tests pass cleanly before opening a PR:
   ```bash
   ruff check src tests scripts models training
   mypy src
   pytest
   ```
3. Do not commit Kaggle competition data, raw spectral parquets, model checkpoints, or third-party notebooks.
