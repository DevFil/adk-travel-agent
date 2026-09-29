"""Task runner per eseguire scenari di benchmark con Google ADK e Arize Phoenix."""

import asyncio
import time
import uuid
from typing import Any, Mapping, Sequence

from google.adk.runners import InMemoryRunner
from google.genai import types

from travel_agent import root_agent, setup_telemetry

# Assicura telemetria Phoenix attiva durante il benchmark
setup_telemetry()


async def run_scenario_async(
    scenario_id: str,
    turns: Sequence[str],
    agent=None,
) -> dict[str, Any]:
    """Esegue una sequenza di turni per un singolo scenario di benchmark

    tramite InMemoryRunner di Google ADK e ne raccoglie le metriche.
    """
    selected_agent = agent or root_agent
    runner = InMemoryRunner(agent=selected_agent)
    unique_suffix = uuid.uuid4().hex[:6]
    session_id = f"bench_{scenario_id}_{unique_suffix}"
    user_id = f"user_{unique_suffix}"

    await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
    )

    executed_tools: list[str] = []
    final_response = ""
    turn_responses: list[str] = []
    start_time = time.time()

    for turn_idx, user_text in enumerate(turns):
        content = types.Content(
            role="user",
            parts=[types.Part(text=user_text)],
        )
        current_turn_text = ""

        try:
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=content,
            ):
                # Cattura le chiamate a funzioni/tool eseguite dal modello
                if hasattr(event, "get_function_calls"):
                    for call in event.get_function_calls():
                        if call.name and call.name not in executed_tools:
                            executed_tools.append(call.name)

                # Controllo di fallback sui parts del contenuto
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if hasattr(part, "function_call") and part.function_call:
                            fname = part.function_call.name
                            if fname and fname not in executed_tools:
                                executed_tools.append(fname)

                # Raccoglie la risposta generata
                if event.is_final_response() and event.content:
                    for part in event.content.parts:
                        if part.text:
                            current_turn_text += part.text
        except Exception as turn_err:
            current_turn_text = f"[Errore Turno {turn_idx + 1}]: {turn_err}"

        turn_responses.append(current_turn_text)
        final_response = current_turn_text

    latency = round(time.time() - start_time, 2)

    # Recupera lo stato finale persistito nella sessione ADK
    session = await runner.session_service.get_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
    )
    final_state = session.state.get("trip", {}) if session else {}

    return {
        "scenario_id": scenario_id,
        "final_response": final_response,
        "turn_responses": turn_responses,
        "executed_tools": executed_tools,
        "final_state": final_state,
        "turns_count": len(turns),
        "latency_seconds": latency,
    }


def benchmark_task(
    input: Any, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Task sincrono per Phoenix Experiments.

    Estrae i turni dal metadata (o dall'input) ed esegue lo scenario.
    """
    meta = metadata or {}
    scenario_id = meta.get("id", "tc-generic")
    turns = meta.get("turns")

    if not turns:
        if isinstance(input, list):
            turns = input
        elif isinstance(input, str):
            turns = [input]
        else:
            turns = [str(input)]

    return asyncio.run(run_scenario_async(scenario_id=scenario_id, turns=turns))
