import os

from .telemetry import setup_telemetry

# Il default ADK è 500: in caso di tool failure può produrre loop molto costosi.
os.environ.setdefault("ADK_MAX_LLM_CALLS", "8")

# Inizializza Arize Phoenix prima di istanziare o importare gli agenti ADK
setup_telemetry()

from .agent import root_agent

__all__ = ["root_agent", "setup_telemetry"]
