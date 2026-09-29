import asyncio
import json
from google.adk.runners import InMemoryRunner
from google.genai import types

from travel_agent import setup_telemetry, root_agent

# Assicura che la telemetria Phoenix sia inizializzata
setup_telemetry()



async def main() -> None:
    runner = InMemoryRunner(agent=root_agent)
    session_id = "terminal_session"
    user_id = "filippo"

    session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
    )

    print("=" * 60)
    print("🌍 AGENTE VIAGGI - TRAVEL COORDINATOR")
    print("Modello collegato:", root_agent.model.model)
    print("Digita un messaggio per iniziare (o Ctrl+C per uscire).")
    print("=" * 60)

    try:
        while True:
            user_msg = input("\nTu: ").strip()
            if not user_msg:
                continue

            content = types.Content(role="user", parts=[types.Part(text=user_msg)])

            print("\n[Agente sta pensando...]")
            async for event in runner.run_async(
                user_id=user_id, session_id=session_id, new_message=content
            ):
                # Mostra se l'agente sta chiamando un tool
                if hasattr(event, "tool_call") and event.tool_call:
                    print(f"  🔧 Tool Call: {event.tool_call.function_calls[0].name}")

                if event.is_final_response() and event.content:
                    for part in event.content.parts:
                        if part.text:
                            print(f"\nAgente:\n{part.text}\n")

            # Mostra lo stato aggiornato
            current_session = await runner.session_service.get_session(
                app_name=runner.app_name, user_id=user_id, session_id=session_id
            )
            if current_session and "trip" in current_session.state:
                trip_data = current_session.state["trip"]
                filtered = {k: v for k, v in trip_data.items() if v not in (None, [], {})}
                print(f"[Stato Viaggio Sincronizzato]: {json.dumps(filtered, ensure_ascii=False)}")

    except (KeyboardInterrupt, EOFError):
        print("\nArrivederci!")


if __name__ == "__main__":
    asyncio.run(main())
