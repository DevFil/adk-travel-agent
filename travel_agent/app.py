"""App ADK del travel agent con la compattazione nativa della cronologia.

Senza compattazione ogni chiamata al modello riceve l'intera conversazione,
compresi i risultati completi dei tool, e il prompt cresce a ogni turno. Ogni
qualche turno ADK riassume con lo stesso modello gli eventi in un unico evento,
che nei prompt successivi sostituisce quelli riassunti. I dati strutturati del
viaggio (vincoli, quotazioni, scelte, itinerario) restano comunque nello stato e
arrivano nel prompt tramite le istruzioni degli agenti.

La compattazione usa la finestra scorrevole (ogni N turni) e non la soglia di
token: con la soglia ADK riassume anche durante il turno, prima della chiamata
al modello, e l'utente aspetta il riassunto (10-30 s) prima della risposta. La
finestra scorrevole riassume solo a turno concluso; ``BackgroundCompactionRunner``
la esegue in background, così ``run_async`` termina subito dopo la risposta.
Misure in ``evaluation/compaction_latency.py``.
"""

import asyncio
import os
from typing import Optional

from google.adk.agents import BaseAgent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.runners import InMemoryRunner

from .agent import root_agent
from .model import get_model
from .stop_judge import stop_judge_plugins
from .thinking_router import thinking_router_plugins

APP_NAME = "travel_agent"
# Turni conclusi dopo i quali si riassume; 0 disattiva. In 9 turni di prova il
# prompt resta sotto i ~10k token, contro i ~15k senza compattazione.
DEFAULT_COMPACTION_INTERVAL = 3
# Turni già riassunti che rientrano nel riassunto successivo, per continuità.
COMPACTION_OVERLAP = 1
# Soglia di token opzionale (0 = spenta, default) per modelli locali a contesto
# ridotto. Attenzione: riassume anche prima della risposta e la rallenta.
DEFAULT_COMPACTION_TOKENS = 0
# Eventi recenti mai riassunti dalla soglia di token: circa l'ultimo scambio.
COMPACTION_RETAINED_EVENTS = 6


def compaction_config() -> Optional[EventsCompactionConfig]:
    interval = int(os.getenv("TRAVEL_AGENT_COMPACTION_INTERVAL", DEFAULT_COMPACTION_INTERVAL))
    tokens = int(os.getenv("TRAVEL_AGENT_COMPACTION_TOKENS", DEFAULT_COMPACTION_TOKENS))
    if interval <= 0 and tokens <= 0:
        return None
    sliding = {"compaction_interval": interval, "overlap_size": COMPACTION_OVERLAP} if interval > 0 else {}
    threshold = {"token_threshold": tokens, "event_retention_size": COMPACTION_RETAINED_EVENTS} if tokens > 0 else {}
    return EventsCompactionConfig(
        # Stesso modello degli agenti ma senza ragionamento: il riassunto passa
        # da ~20 s a pochi secondi.
        summarizer=LlmEventSummarizer(llm=get_model(thinking=False)),
        **sliding,
        **threshold,
    )


def build_app(agent: Optional[BaseAgent] = None) -> App:
    """Nuova App per un runner, con il riassuntore sul modello attivo (MODEL_ID)."""
    return App(
        name=APP_NAME,
        root_agent=agent or root_agent,
        events_compaction_config=compaction_config(),
        # Il giudice prima del router: se chiude il turno, il router scrive la risposta senza thinking.
        plugins=stop_judge_plugins() + thinking_router_plugins(),
    )


class BackgroundCompactionRunner(InMemoryRunner):
    """Runner che esegue la compattazione di fine turno senza farla aspettare.

    ADK la esegue dentro ``run_async`` dopo l'ultimo evento dell'agente: chi
    aspetta la fine del generatore (la web UI invia stato e "done" solo allora)
    aspetterebbe anche il riassunto. Qui parte come task. Se nel frattempo
    arriva un nuovo turno, ADK scarta il riassunto ormai vecchio e lo rifà più
    avanti.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._compaction_tasks: set[asyncio.Task] = set()

    async def _run_post_invocation_compaction(self, **kwargs) -> None:
        task = asyncio.create_task(super()._run_post_invocation_compaction(**kwargs))
        self._compaction_tasks.add(task)
        task.add_done_callback(self._compaction_tasks.discard)

    async def wait_for_compaction(self) -> None:
        """Attende i riassunti in corso (test e misure)."""
        if self._compaction_tasks:
            await asyncio.gather(*self._compaction_tasks)


app = build_app()
