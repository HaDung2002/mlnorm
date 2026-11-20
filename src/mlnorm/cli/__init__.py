"""
mlnorm CLI package.

Public API is just ``main``; subcommand implementations live in
``mlnorm.cli.commands.*`` and are imported directly where needed.
"""

from mlnorm.cli.main import main

__all__ = ["main"]
