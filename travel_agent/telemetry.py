import logging
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_IS_INSTRUMENTED = False


def setup_telemetry():
    """Inizializza l'esportazione OpenTelemetry verso Arize Phoenix.

    Configura sia Google ADK Instrumentor sia LiteLLM Instrumentor.
    Se PHOENIX_ENABLE è impostato su 'false', l'operazione viene saltata.
    """
    global _IS_INSTRUMENTED
    if _IS_INSTRUMENTED:
        return

    # Possibilità di disabilitare Phoenix da variabile d'ambiente
    if os.getenv("PHOENIX_ENABLE", "true").lower() in ("false", "0", "no"):
        return

    try:
        from phoenix.otel import register
        from openinference.instrumentation.google_adk import GoogleADKInstrumentor
        from openinference.instrumentation.litellm import LiteLLMInstrumentor

        collector_endpoint = os.getenv(
            "PHOENIX_COLLECTOR_ENDPOINT",
            "http://127.0.0.1:6006/v1/traces",
        )
        project_name = os.getenv("PHOENIX_PROJECT_NAME", "travel-agency-agent")
        api_key = os.getenv("PHOENIX_API_KEY")

        # Registra il tracer provider verso Phoenix
        tracer_provider = register(
            project_name=project_name,
            endpoint=collector_endpoint,
            api_key=api_key,
            batch=True,
        )

        # 1. Traccia l'orchestrazione Google ADK (agenti, subagenti, tool calls, sessioni)
        GoogleADKInstrumentor().instrument(tracer_provider=tracer_provider)

        # 2. Traccia LiteLLM (chiamate al modello, prompt, completions, token ed errori)
        LiteLLMInstrumentor().instrument(tracer_provider=tracer_provider)

        _IS_INSTRUMENTED = True
        print(
            f"📊 [Arize Phoenix] Telemetria attivata (Progetto: '{project_name}', Endpoint: {collector_endpoint})"
        )
    except Exception as e:
        logger.warning(f"⚠️ [Arize Phoenix] Errore inizializzazione telemetria: {e}")
