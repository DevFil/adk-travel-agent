import os

from .telemetry import setup_telemetry

os.environ.setdefault("ADK_MAX_LLM_CALLS", "8")

setup_telemetry()

from .agent import root_agent
from .app import app, build_app

__all__ = ["app", "build_app", "root_agent", "setup_telemetry"]
