import os
from types import UnionType
from typing import Any, Optional, Union, get_args, get_origin, get_type_hints

from dotenv import load_dotenv
import google.adk.models.lite_llm as adk_lite_llm
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.adk.tools.function_tool import FunctionTool
import json_repair
import pydantic

load_dotenv()


def max_output_tokens(default: int) -> int:
    """Tetto di output token per `generate_content_config`.

    Default per agente (passato da chi chiama), ma sovrascrivibile con la env
    `MAX_OUTPUT_TOKENS`. Serve agli endpoint che pretendono
    `max_completion_tokens > thinking_budget` (es. Qwen cloud/DashScope con
    thinking: budget 8192 > 4096 di default): basta alzare l'env per la run.
    """
    override = (os.getenv("MAX_OUTPUT_TOKENS") or "").strip()
    if override:
        try:
            return int(override)
        except ValueError:
            pass
    return default


# Miglioramento resilienza: parser robusto per tool-call JSON con json_repair
_orig_parse_tool_call = adk_lite_llm._parse_tool_call_arguments

def _robust_parse_tool_call_arguments(arguments):
    try:
        return _orig_parse_tool_call(arguments)
    except Exception:
        try:
            return json_repair.loads(arguments)
        except Exception:
            raise

adk_lite_llm._parse_tool_call_arguments = _robust_parse_tool_call_arguments


# Alcuni modelli emettono gli argomenti delle tool call come stringhe ("350",
# "[\"Bologna\"]"): ADK li passa così come sono e il tool riceve "350" dove la
# firma dichiara un numero. Si convertono nel tipo dichiarato; se la conversione
# fallisce resta il valore originale e decide il tool.
_orig_preprocess_args = FunctionTool._preprocess_args


def _declared_type(annotation):
    """Tipo dichiarato senza Optional; None se assente o unione ambigua."""
    if get_origin(annotation) in (Union, UnionType):
        non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
        return non_none[0] if len(non_none) == 1 else None
    return annotation


def _coerce_string_args(self, args):
    converted = _orig_preprocess_args(self, args)
    try:
        hints = get_type_hints(self.func)
    except Exception:
        return converted
    for name, value in converted.items():
        target = _declared_type(hints.get(name))
        if not isinstance(value, str) or target in (None, str, Any):
            continue
        try:
            raw = json_repair.loads(value) if (get_origin(target) or target) in (list, dict) else value
            converted[name] = pydantic.TypeAdapter(target).validate_python(raw)
        except Exception:
            pass
    return converted


FunctionTool._preprocess_args = _coerce_string_args

# Default a Ollama locale GPU (porta 11435) se non specificato
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:11435/v1")
os.environ.setdefault("OPENAI_API_KEY", "ollama")


_TOOL_CALL_FORMAT_ERROR_MARKERS = (
    "failed to call a function",
    "tool_use_failed",
    "failed_generation",
)
_STRICT_TOOL_RETRY_INSTRUCTION = (
    "RETRY TECNICO: se chiami una funzione, emetti esclusivamente la tool call "
    "nel formato richiesto dal provider. Non aggiungere testo, Markdown, emoji o "
    "caratteri prima o dopo la chiamata. Conserva invariato l'intento dell'utente."
)


def _is_tool_call_format_error(error: Exception) -> bool:
    message = str(error).casefold()
    return any(marker in message for marker in _TOOL_CALL_FORMAT_ERROR_MARKERS)


def _with_system_note(messages, note: str):
    """Copia i messaggi aggiungendo una nota al system prompt (o creandolo)."""
    retry_messages = list(messages or [])
    first = retry_messages[0] if retry_messages else None
    if isinstance(first, dict) and first.get("role") == "system" and isinstance(first.get("content"), str):
        retry_messages[0] = {**first, "content": first["content"] + "\n\n" + note}
    else:
        retry_messages.insert(0, {"role": "system", "content": note})
    return retry_messages


class ResilientLiteLLMClient(LiteLLMClient):
    """Client LiteLLM che ritenta una volta gli errori provider di serializzazione delle tool call (HTTP 400)."""

    async def acompletion(self, model, messages, tools=None, **kwargs):
        try:
            response = await super().acompletion(
                model=model,
                messages=messages,
                tools=tools,
                **kwargs,
            )
        except Exception as error:
            if not tools or not _is_tool_call_format_error(error):
                raise
            # L'HTTP 400 avviene prima dell'esecuzione dei tool: il retry non può
            # duplicare chiamate esterne o modifiche di stato.
            return await super().acompletion(
                model=model,
                messages=_with_system_note(messages, _STRICT_TOOL_RETRY_INSTRUCTION),
                tools=tools,
                **{**kwargs, "temperature": 0},
            )
        return response


# ---------------------------------------------------------------------------
# Controllo del reasoning, indipendente da modello e backend.
#
# Un unico livello astratto (REASONING_EFFORT = off|low|medium|high|max, oppure
# non impostato = default del modello) viene tradotto nei parametri che i vari
# backend OpenAI-compatibili capiscono, così lo stesso agente va su llama.cpp
# (GPU locale), Ollama o cloud senza codice specifico per l'endpoint:
#   - `reasoning_effort` top-level: standard OpenAI, letto dagli endpoint cloud e
#     da Ollama.
#   - `chat_template_kwargs` (enable_thinking / reasoning_effort): per i modelli il
#     cui chat template espone il thinking (Granite, Qwen3, ...) serviti da
#     llama.cpp. È anche l'unico canale che sopravvive ai proxy che rimuovono
#     `reasoning_effort` top-level.
# I budget per livello (es. Low=512, Medium=2048 token) vanno imposti lato server
# (llama.cpp `--reasoning-budget`) o via `max_output_tokens`: il template mappa il
# livello, non conta i token.
# ---------------------------------------------------------------------------

_VALID_EFFORTS = ("off", "low", "medium", "high", "max")

# Tetto DURO di token per il thinking, per livello (come i preset della WebUI di
# llama-server). Inviato come `reasoning_budget_tokens` nel body: il server forza
# la fine del blocco di ragionamento raggiunto il budget, anche se il template lo
# tiene aperto. -1 = illimitato (default del server), quindi non lo inviamo.
_LOCAL_REASONING_BUDGET = {"low": 512, "medium": 2048, "high": 8192, "max": -1}


def _reasoning_effort() -> Optional[str]:
    """Livello di reasoning richiesto, o None per lasciare il default del modello."""
    val = (os.getenv("REASONING_EFFORT") or "").strip().lower()
    if not val:
        # Retrocompatibilità con le vecchie variabili locali.
        if (os.getenv("LOCAL_ENABLE_THINKING") or "").strip().lower() in ("0", "false", "no", "off"):
            return "off"
        val = (os.getenv("LOCAL_REASONING_EFFORT") or "").strip().lower()
    return val if val in _VALID_EFFORTS else None


def _merge_reasoning_kwargs(kwargs: dict, effort: Optional[str], *, is_local: bool) -> dict:
    """Aggiunge a `kwargs` i parametri di reasoning per il livello e il backend dati."""
    if effort is None:
        return kwargs

    extra_body = dict(kwargs.get("extra_body") or {})

    if effort == "off":
        if is_local:
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", False)
            extra_body["chat_template_kwargs"] = ctk
            extra_body.setdefault("reasoning_budget_tokens", 0)
        else:
            extra_body.setdefault("enable_thinking", False)
    else:
        allowed = list(kwargs.get("allowed_openai_params") or [])
        kwargs["reasoning_effort"] = effort
        kwargs["allowed_openai_params"] = [*allowed, "reasoning_effort"]
        if is_local:
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", True)
            ctk.setdefault("reasoning_effort", effort)
            extra_body["chat_template_kwargs"] = ctk
            budget = _LOCAL_REASONING_BUDGET.get(effort, -1)
            if budget >= 0:
                extra_body.setdefault("reasoning_budget_tokens", budget)

    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def get_model(thinking: bool = True) -> LiteLlm:
    """Restituisce il modello configurato (locale llama.cpp/Ollama o endpoint cloud).

    Il reasoning si regola con `REASONING_EFFORT` (off|low|medium|high|max; non
    impostato = default del modello) ed è tradotto per il backend in uso.
    `thinking=False` forza off a prescindere: serve ai compiti di servizio come il
    riassunto della cronologia, dove il ragionamento moltiplica la latenza senza
    migliorare il risultato.
    """
    model_id = os.getenv("MODEL_ID", "qwen3.5:4b")
    api_base = os.getenv("OPENAI_API_BASE", "")
    is_local = "127.0.0.1" in api_base or "localhost" in api_base or "192.168." in api_base


    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    effort = _reasoning_effort() if thinking else "off"
    extra = _merge_reasoning_kwargs({}, effort, is_local=is_local)

    return LiteLlm(
        model=f"openai/{model_id}",
        llm_client=ResilientLiteLLMClient(),
        timeout=timeout,
        **extra,
    )
