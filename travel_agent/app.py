"""App ADK del travel agent con la compattazione nativa della cronologia.

Senza compattazione ogni chiamata al modello riceve l'intera conversazione,
compresi i risultati completi dei tool, e il prompt cresce a ogni turno. Quando
l'ultimo prompt supera la soglia, ADK riassume con lo stesso modello gli eventi
più vecchi in un unico evento e conserva intatti gli ultimi. I dati strutturati
del viaggio (vincoli, quotazioni, scelte, itinerario) restano comunque nello
stato e arrivano nel prompt tramite le istruzioni degli agenti.
"""

import os
from typing import Optional

from google.adk.agents import BaseAgent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer

from .agent import root_agent
from .model import get_model

APP_NAME = "travel_agent"
# Prompt (in token) oltre il quale gli eventi più vecchi vengono riassunti; 0 disattiva.
# Istruzioni, stato e dichiarazioni dei tool occupano già 5-8k token e gli eventi
# conservati contengono i risultati delle ricerche: con una soglia vicina a questa
# base il riassunto (una chiamata al modello, ~20 s) scatterebbe prima di ogni
# chiamata. Con un modello locale a contesto ridotto va abbassata (es. 10000).
DEFAULT_COMPACTION_TOKENS = 16000
# Eventi recenti mai riassunti: circa l'ultimo scambio con i suoi tool.
COMPACTION_RETAINED_EVENTS = 6


def compaction_config() -> Optional[EventsCompactionConfig]:
    tokens = int(os.getenv("TRAVEL_AGENT_COMPACTION_TOKENS", DEFAULT_COMPACTION_TOKENS))
    if tokens <= 0:
        return None
    return EventsCompactionConfig(
        # Stesso modello degli agenti ma senza ragionamento: il riassunto passa
        # da ~20 s a pochi secondi.
        summarizer=LlmEventSummarizer(llm=get_model(thinking=False)),
        token_threshold=tokens,
        event_retention_size=COMPACTION_RETAINED_EVENTS,
    )


def build_app(agent: Optional[BaseAgent] = None) -> App:
    """Nuova App per un runner, con il riassuntore sul modello attivo (MODEL_ID)."""
    return App(
        name=APP_NAME,
        root_agent=agent or root_agent,
        events_compaction_config=compaction_config(),
    )


app = build_app()
