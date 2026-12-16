# Contributing to vispack

Thank you for your interest in contributing to **vispack** (created by [@Xiayuxuann](https://github.com/Xiayuxuann))!

## Reporting Issues
- Include your Python version, OS, `vispack --version`, and a minimal reproducible image/script if possible.
- For visual segmentation bugs, attaching the `--html report.html` output or sample screenshot helps us diagnose rapidly.

## Submitting Pull Requests
1. Fork [Xiayuxuann/vispack](https://github.com/Xiayuxuann/vispack) and create a feature branch (`git checkout -b feat/my-improvement`).
2. Keep base runtime dependencies minimal (`numpy` and `pillow` only); heavy extras (OCR, PDF, detectors) must remain optional in `pyproject.toml`.
3. Add or update unit tests in `tests/` and verify `pytest -v` passes locally.
4. Keep changes focused and document user-facing CLI/API additions in `README.md`, `README_CN.md`, and `CHANGELOG.md`.

## Secondary Development & Attribution (二次开发与署名)
Forks, derivative projects, plugins, and commercial or non-commercial secondary developments based on `vispack` are welcome under the MIT License — please retain the `LICENSE` file and credit **[@Xiayuxuann](https://github.com/Xiayuxuann)** with a link to https://github.com/Xiayuxuann/vispack in your README or documentation.
