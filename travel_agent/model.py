import os
import json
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


class ResilientLiteLLMClient(LiteLLMClient):
    """Riprova una sola volta gli errori provider di serializzazione tool call."""

    async def acompletion(self, model, messages, tools=None, **kwargs):
        try:
            return await super().acompletion(
                model=model,
                messages=messages,
                tools=tools,
                **kwargs,
            )
        except Exception as error:
            if not tools or not _is_tool_call_format_error(error):
                raise

            # L'HTTP 400 avviene prima dell'esecuzione dei tool: il retry non può
            # duplicare chiamate esterne o modifiche di stato. Si limita a
            # correggere la forma dell'output generato dal modello.
            retry_messages = list(messages or [])
            if (
                retry_messages
                and isinstance(retry_messages[0], dict)
                and retry_messages[0].get("role") == "system"
                and isinstance(retry_messages[0].get("content"), str)
            ):
                first_message = dict(retry_messages[0])
                first_message["content"] = (
                    first_message["content"]
                    + "\n\n"
                    + _STRICT_TOOL_RETRY_INSTRUCTION
                )
                retry_messages[0] = first_message
            else:
                retry_messages.insert(
                    0,
                    {"role": "system", "content": _STRICT_TOOL_RETRY_INSTRUCTION},
                )
            retry_kwargs = dict(kwargs)
            retry_kwargs["temperature"] = 0
            return await super().acompletion(
                model=model,
                messages=retry_messages,
                tools=tools,
                **retry_kwargs,
            )


class NoThinkingClient(ResilientLiteLLMClient):
    """Client locale che disattiva il thinking mantenendo il retry tool call."""

    async def acompletion(self, model, messages, tools=None, **kwargs):
        kwargs["reasoning_effort"] = "none"
        allowed = list(kwargs.get("allowed_openai_params") or [])
        kwargs["allowed_openai_params"] = [*allowed, "reasoning_effort"]
        return await super().acompletion(model, messages, tools=tools, **kwargs)


def get_model() -> LiteLlm:
    """Restituisce il modello configurato (Ollama locale o endpoint API cloud compatibile)."""
    model_id = os.getenv("MODEL_ID", "qwen3.5:4b")
    api_base = os.getenv("OPENAI_API_BASE", "")

    # Il parametro reasoning_effort='none' serve solo per Ollama locale.
    # Su endpoint remoti/cloud (come Alibaba Cloud DashScope/MaaS), 'enable_thinking'
    # potrebbe essere obbligatorio o restrittivo (generando errore se disattivato).
    is_local = "127.0.0.1" in api_base or "localhost" in api_base
    client = NoThinkingClient() if is_local else ResilientLiteLLMClient()

    return LiteLlm(
        model=f"openai/{model_id}",
        llm_client=client,
    )
