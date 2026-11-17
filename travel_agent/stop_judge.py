"""Criterio di arresto dinamico: un decision model decide quando smettere di chiamare tool.

``ADK_MAX_LLM_CALLS`` è un tetto fisso: non distingue un agente che sta ancora
lavorando da uno che ripete gli stessi tool, e quando scatta il turno finisce in
errore. Qui, dopo ogni giro di tool, un decision model (``decision_server/``)
risponde in meno di un secondo alla domanda "è già stato fatto tutto ciò che
l'utente ha chiesto?" (e, se attivata, alla domanda "sta ripetendo una chiamata già
fallita?"). Se la risposta è sì, il LLM viene invitato a scrivere la risposta finale;
se chiama comunque un tool e il giudice conferma, la richiesta successiva parte con
``tool_choice="none"`` e il LLM può solo rispondere. Testo e contenuto restano al LLM.

Lo stop è a due livelli perché su llama.cpp ``tool_choice="none"`` lascia i tool nel
prompt ma non interpreta più le chiamate: un modello piccolo che vuole ancora un tool
la scrive come testo, e quel testo diventa la risposta all'utente (2 turni su 16 con
lo stop forzato sul 4B locale). Il solo invito non produce mai chiamate in testo, ma
il modello a volte lo ignora (4 chiamate su 16 turni): il divieto resta per chi insiste.

Si attiva con ``STOP_JUDGE_URL`` (es. ``http://127.0.0.1:8765``); senza, l'agente
si comporta come prima. Se il server non risponde il giudice si astiene e resta
solo il tetto di ADK, che conviene comunque tenere (più alto) come sicurezza.
"""

import json
import logging
import os
from typing import Any, List, Optional, Tuple

import httpx
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

logger = logging.getLogger(__name__)

# Misure locali, non versionate (evaluation/stop_judge/): 71 stati reali dell'evalset (modello cloud
# e 4B locale) più 38 negativi sintetici. Con questa domanda e l'elenco dei tool
# nello stato Sol-2B separa "finito" da "non finito" con AUROC 0,98. laya e
# Kai-0.6B, misurati prima, non separavano.
DEFAULT_MODEL = "sol"
# Probabilità di "finito" da cui si vietano altri tool. Sugli stati reali i "non
# finito" arrivano a 0,51: a 0,55 nessuno stop sbagliato e 7 stop mancati su 62.
# Uno stop sbagliato tronca il lavoro, uno mancato lascia decidere al LLM.
DEFAULT_THRESHOLD = 0.55
# Domanda "sta ripetendo una chiamata fallita?": spenta di default
# (STOP_JUDGE_STUCK_THRESHOLD la attiva; 0,85 è la soglia misurata). Nella versione
# dell'agente del 4 novembre il 27B ripeteva build_itinerary con argomenti non validi
# fino al tetto: quegli stati stanno tra 0,86 e 0,95 dal secondo fallimento, un primo
# fallimento che il modello può correggere arriva a 0,83. Fermare quei loop però fa
# arrendere l'agente: insistendo il modello trovava quasi sempre il formato giusto
# (itinerario prodotto 7 volte su 8 senza giudice, 2 su 4 con la domanda attiva).
DEFAULT_STUCK_THRESHOLD: Optional[float] = None
DEFAULT_TIMEOUT_SECONDS = 5.0
# Ogni risultato di tool entra nello stato del giudice troncato a questa lunghezza.
MAX_RESULT_CHARS = 600
# Contesto di laya-multilingual (default 1024 token): un turno con più tool lo supera.
JUDGE_MAX_LEN = 4096

# In inglese, a scelta A/B e sì/no: tra le formulazioni provate sono quelle che separano meglio.
# Con la seconda domanda attiva viaggiano nella stessa richiesta (circa 0,9 s invece di 0,5 s).
DONE, NOT_DONE = "A", "B"
QUESTIONS = {
    "next": {
        "type": "choice",
        "instructions": "What should the assistant do next?",
        "criteria": {
            DONE: "Every action the user asked for has already been carried out by the listed tool calls: write the final answer now.",
            NOT_DONE: "At least one action the user asked for has not been carried out yet: call another tool.",
        },
    },
    "stuck": {
        "type": "noul",
        "instructions": "Is the assistant repeating a tool call that already failed with the same error, without fixing its cause?",
    },
}
STOP_INSTRUCTION = (
    "Hai già raccolto le informazioni necessarie per questo turno: scrivi ora la risposta "
    "finale all'utente usando i risultati dei tool già ottenuti. Non puoi chiamare altri tool."
)
STUCK_INSTRUCTION = (
    "Le chiamate ai tool di questo turno continuano a fallire con lo stesso errore: non "
    "riprovare. Spiega all'utente cosa non ha funzionato usando i risultati già ottenuti."
)


def _compact(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "…"


def _text(content: Optional[types.Content]) -> str:
    return " ".join(part.text for part in (content.parts or []) if part.text) if content else ""


def turn_steps(contents: List[types.Content]) -> List[str]:
    """Chiamate e risultati dei tool del turno in corso, dalla più vecchia.

    Vuota se l'ultima cosa in cronologia non è il risultato di un tool: alla
    prima chiamata del turno non c'è ancora nulla da giudicare.
    """
    steps: List[str] = []
    for content in reversed(contents):
        parts = [part for part in content.parts or [] if part.function_call or part.function_response]
        if not parts:
            break
        if not steps and not any(part.function_response for part in parts):
            return []
        for part in reversed(parts):
            if part.function_call:
                steps.append(f"Chiamata {part.function_call.name}({_compact(part.function_call.args or {})})")
            else:
                steps.append(f"Risultato {part.function_response.name}: {_compact(part.function_response.response)}")
    return steps[::-1]


class StopJudgePlugin(BasePlugin):
    """Chiude il turno quando il decision model lo giudica concluso: prima invita, poi vieta i tool."""

    def __init__(
        self,
        url: str,
        model: str = DEFAULT_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        stuck_threshold: Optional[float] = DEFAULT_STUCK_THRESHOLD,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(name="stop_judge")
        self.url = url.rstrip("/") + "/v1/decide"
        self.model = model
        self.threshold = threshold
        self.stuck_threshold = stuck_threshold
        self.timeout = timeout
        self._warned = False
        # (invocazione, agente) già invitati a rispondere in questo turno.
        self._invited: set = set()

    async def judge(self, state: str) -> Optional[Tuple[float, Optional[float]]]:
        """P(turno concluso) e P(chiamata fallita ripetuta) secondo il decision model.

        La seconda è ``None`` se la domanda è spenta; tutto è ``None`` se il server non risponde.
        """
        questions = QUESTIONS if self.stuck_threshold is not None else {"next": QUESTIONS["next"]}
        payload = {"model": self.model, "state": state, "questions": questions, "max_len": JUDGE_MAX_LEN}
        try:
            # Client per chiamata: `adk eval` usa più event loop e un client condiviso resterebbe legato al primo.
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.url, json=payload)
                response.raise_for_status()
                answers = response.json()["answers"]
                p_stuck = float(answers["stuck"]["noul"]) if "stuck" in questions else None
                return float(answers["next"]["probabilities"][DONE]), p_stuck
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            if not self._warned:
                logger.warning("Giudice di arresto non disponibile (%s): resta solo ADK_MAX_LLM_CALLS.", error)
                self._warned = True
            return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        steps = turn_steps(llm_request.contents)
        if not steps:
            return None
        # L'elenco dei tool dice al giudice cosa l'agente può ancora fare (AUROC 0,94 -> 0,98).
        state = "Richiesta dell'utente: {}\n\nAzioni dell'assistente in questo turno:\n{}\n\nTool disponibili: {}".format(
            _text(callback_context.user_content), "\n".join(steps), ", ".join(sorted(llm_request.tools_dict))
        )
        verdict = await self.judge(state)
        if verdict is None:
            return None
        p_done, p_stuck = verdict
        done = p_done >= self.threshold
        stuck = p_stuck is not None and p_stuck >= self.stuck_threshold
        logger.info(
            "stop_judge agent=%s p_done=%.3f p_stuck=%s stop=%s",
            callback_context.agent_name, p_done, p_stuck, done or stuck,
        )
        if not (done or stuck):
            return None
        llm_request.append_instructions([STOP_INSTRUCTION if done else STUCK_INSTRUCTION])
        key = (callback_context.invocation_id, callback_context.agent_name)
        if key not in self._invited:
            self._invited.add(key)
            return None
        # Il LLM ha ignorato l'invito: ora i tool sono vietati. Restano dichiarati perché
        # toglierli non impedisce al modello di richiamarli dalla cronologia, e ADK
        # fallirebbe con "Tool not found". Se un backend ignora tool_choice la chiamata
        # viene eseguita e il giudice è richiesto di nuovo.
        llm_request.config.tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)
        )
        return None


def stop_judge_plugins() -> List[BasePlugin]:
    """Plugin da passare all'App: il giudice se ``STOP_JUDGE_URL`` è impostato, altrimenti nessuno."""
    url = os.getenv("STOP_JUDGE_URL", "").strip()
    if not url:
        return []
    return [
        StopJudgePlugin(
            url=url,
            model=os.getenv("STOP_JUDGE_MODEL", DEFAULT_MODEL),
            threshold=float(os.getenv("STOP_JUDGE_THRESHOLD", DEFAULT_THRESHOLD)),
            stuck_threshold=float(os.environ["STOP_JUDGE_STUCK_THRESHOLD"]) if os.getenv("STOP_JUDGE_STUCK_THRESHOLD") else DEFAULT_STUCK_THRESHOLD,
            timeout=float(os.getenv("STOP_JUDGE_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
        )
    ]
