"""Agente specialistico per la selezione e valutazione delle destinazioni (Agent-as-a-Tool)."""

from datetime import datetime
from google.adk.agents import Agent
from google.genai import types

from ..model import get_model
from ..schemas import DestinationAdvice, DestinationAdvisorInput, make_json_output_normalizer
from ..tools.destinations import research_destinations


def get_destination_advisor_instruction(context=None) -> str:
    """Genera dinamicamente le istruzioni del Destination Advisor con data corrente."""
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

    return f"""Sei il Destination Advisor. Oggi è {today_str} ({iso_date}).
Scegli esattamente 2 o 3 città coerenti con input, clima e budget.
Chiama `research_destinations` ESATTAMENTE UNA VOLTA, passando insieme città candidate, origini, periodo, durata, passeggeri e budget per persona.
Periodo e durata ricevuti sono vincoli autoritativi: non sostituirli con il mese corrente né inventare altre date.
Non chiamare nuovamente il tool dopo aver ricevuto i risultati. Non usare previsioni a breve termine per viaggi futuri.
Passa nomi di città completi, mai codici IATA dedotti.
Il tool conclude direttamente il tuo turno. Se non puoi chiamarlo, rispondi solo con JSON valido e compatto:
{{"options":[{{"city":"...","country":"...","iata":"...","why":"...","climate":"...","flight":"...","flight_quote":null,"budget_fit":"..."}}],"recommended_city":"...","recommendation_reason":"...","selection_basis":"climate_only","search_criteria":{{}},"warnings":[]}}
Non usare Markdown né testo fuori dal JSON.
"""


destination_advisor = Agent(
    name="destination_advisor",
    description=(
        "Consulente specialistico per consigliare o valutare le migliori destinazioni di viaggio "
        "in base a periodo, clima reale, budget e interessi dell'utente."
    ),
    mode="single_turn",  # In ADK single_turn espone l'agente come inline tool (Agent-as-a-Tool)
    model=get_model(),
    instruction=get_destination_advisor_instruction,
    tools=[research_destinations],
    input_schema=DestinationAdvisorInput,
    output_key="destination_advice",
    after_model_callback=make_json_output_normalizer(DestinationAdvice),
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=1200,
    ),
    include_contents="none",
)
