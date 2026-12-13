"""Hermes directory-plugin adapter."""
try:
    from .hermes_pii import register
except ImportError:  # imported as a top-level module (e.g. pytest collecting the repo root)
    from hermes_pii import register

__all__ = ["register"]
