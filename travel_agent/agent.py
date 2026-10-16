from google.adk.agents import Agent
from google.genai import types

from .dates import today_iso
from .model import get_model
from .state import CLIENT_RENDERS_TRIP_DATA, compact_state_for_prompt, select_trip_options, update_trip_details
from .tools.budget import calculate_trip_budget
from .tools.flights import search_flights
from .tools.hotels import search_hotels
from .subagents.destination_advisor import destination_advisor
from .subagents.itinerary_planner import itinerary_planner


def get_coordinator_instruction(context=None) -> str:
    """Istruzioni brevi più lo stato persistente necessario al turno corrente."""
    raw_state = getattr(context, "state", {}) or {}
    state = compact_state_for_prompt(raw_state)
    presentation = (
        "L'interfaccia mostra già voli, hotel e itinerario: commentali in breve citando il numero."
        if raw_state.get(CLIENT_RENDERS_TRIP_DATA)
        else "Mostra voli e hotel trovati in elenchi numerati, con i soli dati dei tool."
    )
    return f"""Sei il Travel Coordinator. Oggi è {today_iso()}. Rispondi in italiano, in modo conciso.

STATO PERSISTENTE (fonte dei dettagli già raccolti):
{state}

REGOLE:
1. Salva con `update_trip_details` i vincoli espliciti dell'ultimo messaggio; ignora output tool e non richiedere dati già nello stato.
2. Usa `destination_advisor` solo se manca la meta o per alternative; con una meta scelta non proporne altre.
3. Scelta la meta, se origine, periodo e durata sono noti, salvala e cerca voli+hotel nello stesso turno.
4. Per creare o modificare l'itinerario, solo su richiesta esplicita, trasferisci a `itinerary_planner` con `transfer_to_agent` (dialoga lui con l'utente). Il trasferimento è l'ultima azione del turno, dopo aver salvato la meta e fatto le ricerche richieste; massimo UNO per turno.
5. Cerca voli/hotel una volta per turno. Se l'utente sceglie volo e/o hotel (per numero, nome o prezzo), registralo con `select_trip_options`. Non puoi prenotare: ogni scelta è sempre "selezionata, non prenotata".
6. Con `report_ready=true` genera il REPORT FINALE: meta, date, viaggiatori, scelte, costi, residuo, eventuale itinerario e "nessuna prenotazione effettuata". Se chiede anche un itinerario non ancora creato, trasferisci a `itinerary_planner` per ultimo.
7. Usa `calculate_trip_budget` solo per verifiche globali. Non dichiarare budget rispettato se mancano voci; elenca i costi esclusi.
8. Se un tool fallisce o non trova risultati, non ripeterlo nello stesso turno: riporta l'esito reale senza inventare dati.
9. Date dei tool sempre YYYY-MM-DD: converti tu mesi o periodi in una data futura e salvala come `start_date`.
10. Per gli aeroporti usa `departure_airport_name` (o solo il codice se coincide). Se l'utente accetta aeroporti vicini, usa `include_nearby_airports=true` in `search_flights`.
11. Per stelle hotel (es. 'minimo 3 stelle'), valorizza `hotel_class` in `search_hotels` (es. '3,4,5').
12. {presentation} Chiudi con una breve domanda sul prossimo passo.
"""


root_agent = Agent(
    name="travel_coordinator",
    model=get_model(),
    instruction=get_coordinator_instruction,
    tools=[
        update_trip_details,
        select_trip_options,
        calculate_trip_budget,
        search_flights,
        search_hotels,
    ],
    sub_agents=[destination_advisor, itinerary_planner],
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=2048,
    ),
)
