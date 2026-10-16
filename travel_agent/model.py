import os
from dotenv import load_dotenv
import google.adk.models.lite_llm as adk_lite_llm
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
import json_repair

load_dotenv()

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


class NoThinkingClient(ResilientLiteLLMClient):
    """Client locale (Ollama / PS5) con ragionamento configurabile e retry delle tool call.

    Di default il thinking è disattivato ('none') per Ollama per latenza;
    per PS5LM / llama.cpp non viene inviato 'reasoning_effort' a meno che
    non sia esplicitamente impostato `LOCAL_REASONING_EFFORT`.
    """

    async def acompletion(self, model, messages, tools=None, **kwargs):
        effort = os.getenv("LOCAL_REASONING_EFFORT")
        api_base = os.getenv("OPENAI_API_BASE", "")
        is_ps5 = "8899" in api_base or "8081" in api_base or "ps5" in model.lower()

        if effort:
            kwargs["reasoning_effort"] = effort
            allowed = list(kwargs.get("allowed_openai_params") or [])
            kwargs["allowed_openai_params"] = [*allowed, "reasoning_effort"]
        elif not is_ps5:
            kwargs["reasoning_effort"] = "none"
            allowed = list(kwargs.get("allowed_openai_params") or [])
            kwargs["allowed_openai_params"] = [*allowed, "reasoning_effort"]

        return await super().acompletion(model, messages, tools=tools, **kwargs)


def get_model(thinking: bool = True) -> LiteLlm:
    """Restituisce il modello configurato (Ollama locale o endpoint API cloud compatibile).

    `thinking=False` disattiva il ragionamento anche sugli endpoint cloud: serve per
    compiti di servizio come il riassunto della cronologia, dove il ragionamento
    moltiplica la latenza (es. 12 s contro 2 s) senza migliorare il risultato.
    """
    model_id = os.getenv("MODEL_ID", "qwen3.5:4b")
    api_base = os.getenv("OPENAI_API_BASE", "")

    # Il parametro reasoning_effort='none' serve solo per Ollama locale.
    # Su endpoint remoti/cloud (come Alibaba Cloud DashScope/MaaS), 'enable_thinking'
    # potrebbe essere obbligatorio o restrittivo (generando errore se disattivato).
    is_local = "127.0.0.1" in api_base or "localhost" in api_base or "192.168." in api_base
    client = NoThinkingClient() if is_local else ResilientLiteLLMClient()

    # Senza timeout un provider bloccato terrebbe ferma la conversazione (e il
    # benchmark) fino ai 600 s predefiniti di LiteLLM.
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
    extra = {} if thinking or is_local else {"extra_body": {"enable_thinking": False}}

    return LiteLlm(
        model=f"openai/{model_id}",
        llm_client=client,
        timeout=timeout,
        **extra,
    )
