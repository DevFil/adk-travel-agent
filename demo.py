import asyncio
import json
from google.genai import types

from travel_agent import app, setup_telemetry, root_agent
from travel_agent.app import BackgroundCompactionRunner
from travel_agent.state import CLIENT_RENDERS_TRIP_DATA

# Assicura che la telemetria Phoenix sia inizializzata
setup_telemetry()



async def main() -> None:
    runner = BackgroundCompactionRunner(app=app)
    session_id = "terminal_session"
    user_id = "filippo"

    # La demo stampa da sé l'itinerario dallo stato: il modello non lo ripete.
    await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        state={CLIENT_RENDERS_TRIP_DATA: True},
    )

    print("=" * 60)
    print("🌍 AGENTE VIAGGI - TRAVEL COORDINATOR")
    print("Modello collegato:", root_agent.model.model)
    print("Digita un messaggio per iniziare (o Ctrl+C per uscire).")
    print("=" * 60)

    last_itinerary = None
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
                for fc in event.get_function_calls():
                    print(f"  🔧 Tool Call: {fc.name}")

                if event.is_final_response() and event.content:
                    for part in event.content.parts:
                        # Le parti 'thought' sono il ragionamento interno del modello, non la risposta.
                        if part.text and not part.thought:
                            print(f"\nAgente:\n{part.text}\n")

            # Mostra lo stato aggiornato
            current_session = await runner.session_service.get_session(
                app_name=runner.app_name, user_id=user_id, session_id=session_id
            )
            if current_session and "trip" in current_session.state:
                trip_data = current_session.state["trip"]
                filtered = {k: v for k, v in trip_data.items() if v not in (None, [], {})}
                print(f"[Stato Viaggio Sincronizzato]: {json.dumps(filtered, ensure_ascii=False)}")
                # Nel terminale non ci sono le schede della web UI: l'itinerario si stampa dallo stato.
                itinerary = current_session.state.get("itinerary_plan")
                if isinstance(itinerary, dict) and itinerary != last_itinerary:
                    last_itinerary = itinerary
                    print(f"\n[Itinerario: {itinerary.get('destination', '')}]")
                    for day in itinerary.get("days") or []:
                        print(f"  {day.get('label')}: {day.get('morning')} | {day.get('afternoon')} | {day.get('evening')}")

    except (KeyboardInterrupt, EOFError):
        print("\nArrivederci!")


if __name__ == "__main__":
    asyncio.run(main())
