"""Offline, fail-closed, cloud-only PII redaction for Hermes Agent."""
from .plugin import register

__version__ = "0.6.0.dev1"
__all__ = ["register"]
