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


class NoThinkingClient(LiteLLMClient):
    """Client LiteLLM che disattiva il thinking per massimizzare la velocità con Qwen su Ollama locale."""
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
    client = NoThinkingClient() if is_local else LiteLLMClient()

    return LiteLlm(
        model=f"openai/{model_id}",
        llm_client=client,
    )
