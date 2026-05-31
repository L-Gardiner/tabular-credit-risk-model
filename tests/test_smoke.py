"""Smoke tests: the package imports and core wiring exists."""

import importlib


def test_package_imports() -> None:
    mod = importlib.import_module("credit_risk")
    assert hasattr(mod, "__version__")


def test_config_loads() -> None:
    from credit_risk.config import settings

    assert settings.app_name
