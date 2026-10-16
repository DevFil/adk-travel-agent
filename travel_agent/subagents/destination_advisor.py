"""Agente specialistico per la selezione e valutazione delle destinazioni (Agent-as-a-Tool)."""

from google.adk.agents import Agent
from google.genai import types

from ..dates import today_iso
from ..model import get_model
from ..schemas import DestinationAdvisorInput
from ..tools.destinations import research_destinations
from ..tools.explore import explore_destinations


def get_destination_advisor_instruction(context=None) -> str:
    """Genera dinamicamente le istruzioni del Destination Advisor con data corrente."""
    return f"""Sei il Destination Advisor. Oggi è {today_iso()}.
Rispetta i vincoli espliciti in `user_request` (area geografica, tipo di meta, clima).
1. Chiama UNA VOLTA `explore_destinations` con l'aeroporto principale di ogni città di partenza, periodo, durata e budget per persona; se l'utente indica un'area geografica, passala come `area_bounding_box`.
2. Tra le mete trovate scegli 2 o 3 città coerenti con la richiesta (clima nel periodo, tipo di meta) e chiama UNA VOLTA `research_destinations` con i loro nomi esatti, origini, periodo, durata, passeggeri e budget. Se `explore_destinations` fallisce o non trova mete adatte, scegli tu 2 o 3 città.
Periodo (data YYYY-MM-DD) e durata ricevuti sono vincoli autoritativi: non sostituirli né inventare altre date.
Non ripetere i tool dopo aver ricevuto i risultati. Non usare previsioni a breve termine per viaggi futuri.
Passa nomi di città completi, mai codici IATA dedotti.
Dopo `research_destinations` rispondi in italiano con un confronto breve: per ogni città clima, volo (compagnia, aeroporto, prezzo A/R a persona, date; indica se è una stima di Google Explore) e compatibilità con il budget; poi la città consigliata e il motivo.
Usa solo i dati restituiti dai tool, senza inventarne.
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
    tools=[explore_destinations, research_destinations],
    input_schema=DestinationAdvisorInput,
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=1200,
    ),
    include_contents="none",
)
