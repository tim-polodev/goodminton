# Contributing to Goodminton

Thank you for your interest in contributing to Goodminton!

## Development Setup

### Prerequisites
- Python `>=3.11,<3.14`
- `ffmpeg` and `ffprobe` on `PATH`
- [`uv`](https://docs.astral.sh/uv/)

### Install Locally

```bash
git clone https://github.com/tim-polodev/goodminton.git
cd goodminton
uv sync --group dev
uv run pytest -q
```

## Making Changes

1. Fork the repository and create a descriptive branch from `main` (e.g., `feat/shuttle-smoothing` or `fix/calibration-aspect`).
2. Keep changes focused and add or update unit tests under `tests/`.
3. Ensure tests do not require network downloads, GPU hardware, or private video files (mock external model weights or video probes where needed).
4. Run the full test suite before opening a pull request:

```bash
uv run pytest -q
```

5. Do not commit personal videos, model weights (`*.pt`, `*.onnx`), credentials, or generated `outputs/` artifacts.

## Pull Request Process

- Fill out the pull request template with a clear summary and test verification notes.
- By contributing, you agree that your contributions will be licensed under the repository's [AGPL-3.0 license](LICENSE).
