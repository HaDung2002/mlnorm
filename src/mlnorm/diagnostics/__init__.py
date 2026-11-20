"""Diagnostic helpers shared by the scripts under ``scripts/``.

These live in the package rather than beside the scripts because the smoke-test
helpers are copied into a run directory to keep a finished run self-contained;
a sibling-file import would break that, while ``mlnorm`` is importable wherever
the scripts run.
"""
