"""Itinerary Planner — Variante A: Agent-as-a-Tool (single_turn).

Riceve destinazione, durata, date e interessi dal Travel Coordinator e restituisce
un itinerario strutturato giorno per giorno (mattina / pomeriggio / sera),
adattando le attività alle previsioni meteo e alle attrazioni reali trovate via API.
"""

from datetime import datetime
from google.adk.agents import Agent
from google.genai import types

from ..model import get_model
from ..schemas import ItineraryPlan, ItineraryPlannerInput, make_json_output_normalizer
from ..tools.itinerary import build_itinerary


def get_itinerary_planner_instruction(context=None) -> str:
    """Genera dinamicamente le istruzioni dell'Itinerary Planner con data corrente."""
    now = datetime.now()
    months_it = {
        1: "Gennaio", 2: "Febbraio", 3: "Marzo", 4: "Aprile", 5: "Maggio", 6: "Giugno",
        7: "Luglio", 8: "Agosto", 9: "Settembre", 10: "Ottobre", 11: "Novembre", 12: "Dicembre"
    }
    days_it = {
        0: "Lunedì", 1: "Martedì", 2: "Mercoledì", 3: "Giovedì",
        4: "Venerdì", 5: "Sabato", 6: "Domenica"
    }
    today_str = f"{days_it[now.weekday()]} {now.day} {months_it[now.month]} {now.year}"
    iso_date = now.strftime("%Y-%m-%d")

    return f"""Sei l'Itinerary Planner. Oggi è {today_str} ({iso_date}).
Crea esattamente `duration_days` giornate, in italiano.
Chiama `build_itinerary` ESATTAMENTE UNA VOLTA, passando tutti i dati ricevuti.
Il tool cerca luoghi reali, aggiunge il clima mensile, salva il piano e conclude direttamente il tuo turno.
Non richiamare il tool dopo il risultato. Se non puoi chiamarlo, rispondi solo con JSON valido e compatto.
Non usare Markdown né testo fuori dal JSON.
"""


itinerary_planner = Agent(
    name="itinerary_planner",
    description=(
        "Pianificatore specialistico di itinerari day-by-day. "
        "Dato una destinazione, durata, date e interessi dell'utente, costruisce un piano "
        "giorno per giorno (mattina/pomeriggio/sera) con attrazioni reali, adattato al meteo."
    ),
    mode="single_turn",  # Variante A: Agent-as-a-Tool — risposta unica al Coordinator
    model=get_model(),
    instruction=get_itinerary_planner_instruction,
    tools=[build_itinerary],
    input_schema=ItineraryPlannerInput,
    output_key="itinerary_plan",
    after_model_callback=make_json_output_normalizer(ItineraryPlan),
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=2200,
    ),
    include_contents="none",
)
