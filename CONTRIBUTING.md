# Contributing

Thanks for your interest in contributing!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ruff mypy pytest pytest-cov
```

## Quality Checks

Run all checks locally before opening a pull request:

```bash
ruff check src/ tests/
pytest --cov=src --cov-report=term-missing tests/
```

## Pull Request Guidelines

- Open an issue first for substantial features or architectural changes.
- Include unit and end-to-end regression tests covering edge cases.
- Keep commits focused and follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`).
