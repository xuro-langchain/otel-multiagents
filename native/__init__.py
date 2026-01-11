"""
Native agents - pure Python implementations with minimal dependencies.
Only use langsmith.wrappers.wrap_openai() for tracing, no other framework deps.
"""

from .research_agent import run

__all__ = ["run"]
