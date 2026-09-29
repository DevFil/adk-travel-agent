from datetime import datetime
from google.adk.agents import Agent
from google.genai import types

from .callbacks import (
    enforce_non_booking_language,
    guard_tool_routing,
    persist_turn_constraints,
)
from .model import get_model
from .state import compact_state_for_prompt, update_trip_details
from .tools.budget import calculate_trip_budget
from .tools.flights import search_flights
from .tools.hotels import search_hotels
from .subagents.destination_advisor import destination_advisor
from .subagents.itinerary_planner import itinerary_planner


def get_coordinator_instruction(context=None) -> str:
    """Istruzioni brevi più lo stato persistente necessario al turno corrente."""
    now = datetime.now()
    months_it = {
        1: "Gennaio", 2: "Febbraio", 3: "Marzo", 4: "Aprile", 5: "Maggio", 6: "Giugno",
        7: "Luglio", 8: "Agosto", 9: "Settembre", 10: "Ottobre", 11: "Novembre", 12: "Dicembre"
    }
    days_it = {
        0: "Lunedì", 1: "Martedì", 2: "Mercoledì", 3: "Giovedì", 4: "Venerdì", 5: "Sabato", 6: "Domenica"
    }
    today_str = f"{days_it[now.weekday()]} {now.day} {months_it[now.month]} {now.year}"
    iso_date = now.strftime("%Y-%m-%d")

    state = compact_state_for_prompt(getattr(context, "state", {}) or {})
    return f"""Sei il Travel Coordinator. Oggi è {today_str} ({iso_date}). Rispondi in italiano, in modo conciso.

STATO PERSISTENTE (fonte dei dettagli già raccolti):
{state}

REGOLE:
1. Salva solo vincoli espliciti dell'ultimo messaggio; ignora output tool e non richiedere dati già nello stato.
2. Usa `destination_advisor` solo se manca la meta o per alternative; con una meta scelta non proporne altre.
3. Scelta la meta, se origine, periodo e durata sono noti, salvala e cerca voli+hotel nello stesso turno.
4. Usa `itinerary_planner` solo su richiesta esplicita o per modificare `itinerary_plan`. Massimo UNA volta per turno.
5. Cerca voli/hotel una volta per turno. Non puoi prenotare: ogni scelta è sempre "selezionata, non prenotata".
6. Con `report_ready=true` genera il REPORT FINALE: meta, date, viaggiatori, scelte, costi, residuo, eventuale itinerario e "nessuna prenotazione effettuata". Se richiesto l'itinerario, esegui prima il planner.
7. Usa `calculate_trip_budget` solo per verifiche globali. Non dichiarare budget rispettato se mancano voci; elenca i costi esclusi.
8. Se un tool fallisce o non trova risultati, non ripeterlo nello stesso turno: riporta l'esito reale senza inventare dati.
9. Mesi senza anno indicano la prossima occorrenza; `representative_period` è una data campione.
10. Per gli aeroporti usa `departure_airport_name` (o solo il codice se coincide).
11. Nelle revisioni di `itinerary_plan`, conserva volo/hotel scelti e non ripetere ricerche logistiche.
12. Per stelle hotel (es. 'minimo 3 stelle'), valorizza `hotel_class` in `search_hotels` (es. '3,4,5').
"""


root_agent = Agent(
    name="travel_coordinator",
    model=get_model(),
    instruction=get_coordinator_instruction,
    tools=[
        update_trip_details,
        calculate_trip_budget,
        search_flights,
        search_hotels,
    ],
    sub_agents=[destination_advisor, itinerary_planner],
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=2048,
    ),
    before_model_callback=persist_turn_constraints,
    before_tool_callback=guard_tool_routing,
    after_model_callback=enforce_non_booking_language,
    include_contents="none",
)
