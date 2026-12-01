"""Errors raised by the memory pipeline. Messages never include content."""

from __future__ import annotations


class PipelineError(Exception):
    """A pipeline step failed; the message carries ids and reasons only."""


class LLMError(PipelineError):
    """A model call failed (transport, status or malformed response)."""
