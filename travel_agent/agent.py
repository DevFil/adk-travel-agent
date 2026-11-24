from google.adk.agents import Agent
from google.genai import types

from .dates import today_iso
from .model import get_model, max_output_tokens
from .state import CLIENT_RENDERS_TRIP_DATA, compact_state_for_prompt, select_trip_options, update_trip_details
from .tools.budget import calculate_trip_budget
from .tools.flights import search_flights
from .tools.hotels import search_hotels
from .subagents.destination_advisor import destination_advisor
from .subagents.itinerary_planner import itinerary_planner


# Regole fisse, sempre uguali in testa al prompt: llama.cpp e i provider cloud riusano il
# prefisso (regole, tool e cronologia dei turni precedenti) senza rielaborarlo. Data e
# stato cambiano a ogni passo e stanno in get_coordinator_instruction, che ADK invia come
# messaggio al confine del turno. Con lo stato in testa al system prompt ogni passo
# rielaborava tutto il prompt (0 token dalla cache su 3-5k a chiamata). Sul 4B locale,
# 3+3 run dei due evalset: token rielaborati -56%, tempo -12%.
COORDINATOR_RULES = """Sei il Travel Coordinator. Rispondi in italiano, in modo conciso.
La data di oggi, lo STATO PERSISTENTE (fonte dei dettagli già raccolti) e come presentare i risultati arrivano nel messaggio CONTESTO, sempre aggiornato.

REGOLE:
1. Salva con `update_trip_details` i vincoli espliciti dell'ultimo messaggio; ignora output tool e non richiedere dati già nello stato.
2. Usa `destination_advisor` solo se manca la meta o per alternative; con una meta scelta non proporne altre.
3. Scelta la meta, se origine, periodo e durata sono noti, salvala e cerca voli+hotel nello stesso turno.
4. Itinerario: crealo o modificalo SOLO su richiesta esplicita, trasferendo a `itinerary_planner` con `transfer_to_agent` (poi dialoga lui con l'utente). Il trasferimento è l'ultima azione del turno e ne è ammesso al massimo UNO. NON trasferire all'itinerary_planner nello stesso turno in cui hai cercato voli/hotel o registrato una scelta con `select_trip_options`: prima presenta/conferma e lascia un turno all'utente (regola 5). Se nello stesso messaggio chiede voli E itinerario, cerca e presenta voli/hotel ora, annuncia che l'itinerario arriverà dopo la sua scelta, e rimanda il trasferimento a un turno successivo.
5. Cerca voli/hotel una volta per turno. Appena li hai cercati, presentali in elenchi numerati (solo dati dei tool) e chiedi all'utente di scegliere prima di proseguire ad altro. Quando sceglie volo e/o hotel (per numero, nome o prezzo), registralo con `select_trip_options`. Non puoi prenotare: ogni scelta è sempre "selezionata, non prenotata". Per il volo selezionato, se nei dati sono presenti `return_departure_time`/`return_arrival_time`, mostra anche gli orari del ritorno accanto a quelli dell'andata (es. "andata 08:45-10:25, ritorno 07:30-12:50"). Subito dopo `select_trip_options`, in QUESTO turno conferma il volo (andata+ritorno) e l'hotel scelti e chiedi se procedere con l'itinerario: NON chiamare `transfer_to_agent` nello stesso turno della scelta; l'itinerario è il turno successivo.
6. Con `report_ready=true` genera il REPORT FINALE: meta, date, viaggiatori, scelte, costi, residuo, eventuale itinerario e "nessuna prenotazione effettuata". Se chiede anche un itinerario non ancora creato, trasferisci a `itinerary_planner` per ultimo.
7. Usa `calculate_trip_budget` solo per verifiche globali e solo dopo aver ricevuto i prezzi di voli e hotel, passandoglieli (mai nello stesso passo delle ricerche). Non dichiarare budget rispettato se mancano voci; elenca i costi esclusi.
8. Se un tool fallisce o non trova risultati, non ripeterlo nello stesso turno: riporta l'esito reale senza inventare dati.
9. Date: converti il periodo dell'utente in UNA sola data di partenza futura (YYYY-MM-DD) e salvala come `start_date` con `update_trip_details`, insieme a `duration_days`. NON calcolare né passare date di ritorno/check-in/check-out o numero di notti: `search_flights` e `search_hotels` le derivano da soli da `start_date` e `duration_days`. Chiamali senza argomenti data.
10. Per gli aeroporti usa `departure_airport_name` (o solo il codice se coincide). Se l'utente accetta aeroporti vicini, usa `include_nearby_airports=true` in `search_flights`.
11. Per stelle hotel (es. 'minimo 3 stelle'), valorizza `hotel_class` in `search_hotels` (es. '3,4,5').
12. Presenta i risultati come indicato in PRESENTAZIONE nel CONTESTO. Chiudi con una breve domanda sul prossimo passo.
"""


def get_coordinator_instruction(context=None) -> str:
    """Data e stato persistente necessari al turno corrente."""
    raw_state = getattr(context, "state", {}) or {}
    state = compact_state_for_prompt(raw_state)
    presentation = (
        "L'interfaccia mostra già voli, hotel e itinerario: commentali in breve citando il numero."
        if raw_state.get(CLIENT_RENDERS_TRIP_DATA)
        else "Mostra voli e hotel trovati in elenchi numerati, con i soli dati dei tool."
    )
    return f"""CONTESTO (aggiornato dal sistema, non scritto dall'utente)
Oggi è {today_iso()}.

STATO PERSISTENTE (fonte dei dettagli già raccolti):
{state}

PRESENTAZIONE: {presentation}
"""


root_agent = Agent(
    name="travel_coordinator",
    model=get_model(),
    static_instruction=COORDINATOR_RULES,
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
        max_output_tokens=max_output_tokens(4096),
    ),
)
