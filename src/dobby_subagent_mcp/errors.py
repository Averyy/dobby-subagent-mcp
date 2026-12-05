"""Errors shared by the runner and its worker backends."""

from __future__ import annotations


class InvocationValidationError(ValueError):
    """An anticipated caller error that can be safely shown at the tool boundary."""


class RunnerError(RuntimeError):
    pass


class UnreadableConfigError(RunnerError):
    """The user's own configuration cannot be read safely: a setup problem to fix, not a sandbox violation."""
