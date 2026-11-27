"""Thinking solo dove serve: un decision model decide, passo per passo, se il LLM deve ragionare.

Sul modello locale piccolo il thinking è circa 2/3 del tempo di generazione, ma la
maggior parte dei passi di un turno (salvare i dettagli dati dall'utente, chiamare il
tool ovvio, riassumere risultati già ottenuti) non ne ha bisogno: rigiocati senza
thinking danno la stessa azione. Prima di ogni passo il decision model (``decision_server/``)
risponde in circa 0,4 s alla domanda "il prossimo passo è abbastanza semplice da farlo
senza pensarci?"; se sì, il passo va allo stesso modello con il reasoning spento. La
richiesta (istruzioni, tool, cronologia) non cambia: il router sceglie solo quanto
ragionare, testo e azioni restano al LLM. È l'idea di ARES (arXiv 2603.07915) con due
livelli, il ``REASONING_EFFORT`` configurato oppure spento.

Dopo un risultato di tool il decision model risponde anche a una seconda domanda: "la
risposta deve calcolare un importo nuovo?". Riassumere risultati è un passo semplice, ma
non quando l'utente chiede un totale per più persone o una quota a testa: senza thinking
il 4B sbaglia i conti (held-out: totale per due 5/5 -> 1/5). Il passo va senza thinking
solo se le due risposte sono d'accordo.

Se il passo senza thinking non va a buon fine (errore, timeout, risposta troncata o vuota,
tool call scritta come testo) lo si rifà con il thinking: non c'è effetto da annullare,
perché nessun tool è ancora stato eseguito. Ogni risposta porta in ``custom_metadata``
la scelta fatta, così le misure e la telemetria distinguono i due percorsi.

Si attiva con ``THINKING_ROUTER_URL``; senza, o se il server non risponde, ogni passo
usa ``REASONING_EFFORT`` come prima.
"""

import asyncio
import logging
import os
from typing import Dict, List, Optional, Tuple

import httpx
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from .model import get_model
from .stop_judge import DEFAULT_MODEL, DEFAULT_TIMEOUT_SECONDS, decision_client, judge_state

logger = logging.getLogger(__name__)

# Sì/no sulla semplicità del passo: tra le formulazioni provate è quella che separa meglio
# (AUROC 0,76; "serve ragionare con attenzione?" 0,48, scelta A/B 0,68).
QUESTION = {
    "simple": {
        "type": "noul",
        "instructions": "Is the assistant's next step simple enough to do without thinking it through "
        "(saving stated details, calling the obvious tool, or summarising results already obtained)?",
    }
}
# "Semplice" mette anche i conti tra i riassunti e le riformulazioni non li separano (i
# due casi del held-out restano sotto soglia): serve una domanda a parte, solo dopo un tool.
# Sui passi registrati del core la soglia 0,6 rimette il thinking su un solo passo veloce
# su 26 e prende entrambi i casi (0,69 e 0,67).
CALC_QUESTION = {
    "calc": {
        "type": "noul",
        "instructions": "Must the assistant compute a new amount (a sum, a total for several people, "
        "or a per-person share) that is not already written in the results?",
    }
}
DEFAULT_CALC_THRESHOLD = 0.6
# Probabilità di "serve ragionare" (1 - "semplice") sotto cui il passo va al modello
# senza thinking. Il passo più basso tra quelli che ne hanno bisogno, la risposta con il
# controllo del budget, sta a 0,39: la soglia è appena sotto.
DEFAULT_THRESHOLD = 0.38
# Tempo massimo del passo senza thinking prima di rifarlo con il thinking. Nelle prove sul
# 4B una richiesta senza thinking è rimasta appesa fino al timeout di litellm (925 s per
# una risposta di 986 caratteri); di norma il passo dura pochi secondi.
DEFAULT_FAST_TIMEOUT_SECONDS = 120.0
# Chiave di ``custom_metadata`` con la scelta del router.
METADATA_KEY = "thinking_router"


def _fast_failure(response: Optional[LlmResponse]) -> Optional[str]:
    """Perché la risposta senza thinking non va usata; ``None`` se va bene."""
    if response is None or response.error_code:
        return f"errore {response.error_code if response else 'nessuna risposta'}"
    if response.finish_reason == types.FinishReason.MAX_TOKENS:
        return "risposta troncata"
    parts = [part for part in (response.content.parts if response.content else None) or [] if not part.thought]
    if not any(part.function_call or (part.text or "").strip() for part in parts):
        return "risposta vuota"
    # Su llama.cpp una chiamata non interpretata arriva come testo e finirebbe all'utente.
    if any("<tool_call>" in (part.text or "") for part in parts):
        return "tool call scritta come testo"
    return None


class ThinkingRouterPlugin(BasePlugin):
    """Fa eseguire al modello senza thinking i passi che il decision model giudica semplici."""

    def __init__(
        self,
        url: str,
        model: str = DEFAULT_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        calc_threshold: float = DEFAULT_CALC_THRESHOLD,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        fast_llm: Optional[BaseLlm] = None,
        fast_timeout: float = DEFAULT_FAST_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(name="thinking_router")
        self.url = url
        self.model = model
        self.threshold = threshold
        self.calc_threshold = calc_threshold
        self.timeout = timeout
        self.fast_timeout = fast_timeout
        # Lo stesso client del giudice di arresto, se attivo: dopo un tool basta un consulto.
        self.client = decision_client(url, model, timeout)
        self.client.register(QUESTION, first_step=True)
        self.client.register(CALC_QUESTION, first_step=False)
        # Stesso endpoint e modello degli agenti, con il reasoning spento ma lo stesso
        # prompt: alternando i due modelli la cache del prefisso resta valida.
        self.fast_llm = fast_llm or get_model(thinking=False, same_prompt=True)
        self._warned = False
        # (invocazione, agente) -> probabilità dei passi lasciati al modello con thinking.
        self._pending: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}

    async def needs_reasoning(self, state: str, first_step: bool = False) -> Tuple[Optional[float], Optional[float]]:
        """P(il passo richiede ragionamento) e, dopo un tool, P(deve calcolare un importo nuovo).

        ``(None, None)`` se il server non risponde; al primo passo la seconda è ``None``.
        """
        try:
            answers = await self.client.ask(state, first_step=first_step)
            reasoning = 1 - float(answers["simple"]["noul"])
            calc = None if first_step else float(answers["calc"]["noul"])
            return reasoning, calc
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            if not self._warned:
                logger.warning("Router del thinking non disponibile (%s): resta REASONING_EFFORT.", error)
                self._warned = True
            return None, None

    async def fast_response(self, llm_request: LlmRequest) -> Optional[LlmResponse]:
        """Risposta del modello senza thinking alla stessa richiesta; ``None`` se non è usabile."""
        async def generate() -> Optional[LlmResponse]:
            response = None
            async for chunk in self.fast_llm.generate_content_async(llm_request):
                if not chunk.partial:
                    response = chunk
            return response

        try:
            response = await asyncio.wait_for(generate(), timeout=self.fast_timeout)
            reason = _fast_failure(response)
        except asyncio.TimeoutError:
            response, reason = None, f"oltre {self.fast_timeout:.0f} s"
        except Exception as error:  # qualunque errore del passo veloce: lo rifà il modello con thinking
            response, reason = None, f"{type(error).__name__}: {error}"
        if reason is None:
            return response
        logger.warning("Passo senza thinking scartato (%s): lo rifà il modello con thinking.", reason)
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        state = judge_state(callback_context, llm_request)
        first_step = state is None
        if first_step:
            state = judge_state(callback_context, llm_request, first_step=True)
        reasoning, calc = await self.needs_reasoning(state, first_step)
        fast = reasoning is not None and reasoning < self.threshold and (calc is None or calc < self.calc_threshold)
        scores = {"p_reasoning": reasoning, "p_calc": calc}
        logger.info("thinking_router agent=%s p_reasoning=%s p_calc=%s thinking=%s", callback_context.agent_name, reasoning, calc, not fast)
        # La risposta restituita qui sostituisce la chiamata al modello dell'agente: la
        # richiesta è la stessa (istruzioni, tool, cronologia), cambia solo il reasoning.
        response = await self.fast_response(llm_request) if fast else None
        if response is None:
            self._pending[(callback_context.invocation_id, callback_context.agent_name)] = scores
            return None
        response.custom_metadata = {**(response.custom_metadata or {}), METADATA_KEY: {"thinking": False, **scores}}
        return response

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        # Solo le risposte del modello con thinking passano di qui: quelle senza le
        # restituisce before_model_callback e ADK non chiama gli after_model_callback.
        if llm_response.partial:
            return None
        key = (callback_context.invocation_id, callback_context.agent_name)
        if key in self._pending:
            llm_response.custom_metadata = {
                **(llm_response.custom_metadata or {}),
                METADATA_KEY: {"thinking": True, **self._pending.pop(key)},
            }
        # Modificata sul posto: restituirla salterebbe gli after_model_callback successivi.
        return None


def thinking_router_plugins() -> List[BasePlugin]:
    """Plugin da passare all'App: il router se ``THINKING_ROUTER_URL`` è impostato, altrimenti nessuno."""
    url = os.getenv("THINKING_ROUTER_URL", "").strip()
    if not url:
        return []
    return [
        ThinkingRouterPlugin(
            url=url,
            model=os.getenv("THINKING_ROUTER_MODEL", DEFAULT_MODEL),
            threshold=float(os.getenv("THINKING_ROUTER_THRESHOLD", DEFAULT_THRESHOLD)),
            calc_threshold=float(os.getenv("THINKING_ROUTER_CALC_THRESHOLD", DEFAULT_CALC_THRESHOLD)),
            timeout=float(os.getenv("THINKING_ROUTER_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
            fast_timeout=float(os.getenv("THINKING_ROUTER_FAST_TIMEOUT_SECONDS", DEFAULT_FAST_TIMEOUT_SECONDS)),
        )
    ]
