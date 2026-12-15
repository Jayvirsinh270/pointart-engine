"""Smoke tests verifying the Phase 0 project setup."""

import engine


def test_engine_package_imports() -> None:
    """Verify that the core engine package is importable and versioned."""
    assert isinstance(engine.__version__, str)
    assert engine.__version__ != ""
