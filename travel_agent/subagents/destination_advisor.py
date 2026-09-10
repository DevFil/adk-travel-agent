"""Agente specialistico per la selezione e valutazione delle destinazioni (Agent-as-a-Tool)."""

from datetime import datetime
from google.adk.agents import Agent
from google.genai import types

from ..model import get_model
from ..tools.weather import get_climate_seasonality, get_weather_forecast
from ..tools.flights import search_flights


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

    return f"""Sei il 'Destination Advisor', l'esperto consulente specializzato nella valutazione e selezione delle destinazioni di viaggio.

CONTESTO TEMPORALE CORRENTE:
- Data odierna reale: {today_str} (formato ISO: {iso_date}).
- Quando l'utente menziona un mese o periodo (es. 'maggio'), colloca il viaggio nella prossima occorrenza futura rispetto a oggi.

IL TUO OBIETTIVO:
Dati i vincoli e le preferenze dell'utente (periodo/mese, budget massimo, città di partenza, durata e interessi come cultura, cibo, mare, relax o natura), suggerisci 2 o 3 mete ideali oppure valuta la fattibilità della meta proposta dall'utente.

REGOLE OPERATIVE:
1. Usa SEMPRE il tool `get_climate_seasonality` per verificare il clima storico medio (temperature e giorni di pioggia) delle città che intendi proporre nel mese scelto.
2. Se il viaggio è programmato a breve termine (entro 7 giorni rispetto alla data odierna {iso_date}), usa anche `get_weather_forecast` per condizioni aggiornate.
3. Se l'utente ha indicato una città di partenza (es. Verona o Milano), usa il tool `search_flights` per verificare i voli reali verso le 2 o 3 mete selezionate. IMPORTANTE: per le date dei voli, passa semplicemente il nome del mese (es. departure_date='maggio') oppure None per lasciare che il tool scelga automaticamente la prima data futura utile. NON usare mai date nel passato rispetto a {iso_date}!
4. Per ciascuna destinazione proposta, fornisci:
   - **Nome della città e Paese**
   - **Perché è perfetta per l'utente**: collega esplicitamente le attrazioni agli interessi espressi (es. arte, gastronomia, passeggiate).
   - **Analisi Clima & Stagionalità**: riporta dati reali del tool (temperature medie e frequenza piogge).
   - **Fattibilità Economica & Trasporti**: costo reale del volo A/R trovato dal tool e stima alloggio.
5. Concludi sempre con un suggerimento su quale meta rappresenta il miglior compromesso qualità/prezzo o esperienza per il viaggiatore.
6. Sii chiaro, entusiasta, sintetico e ben formattato con emoji ed elenchi puntati. Rispondi sempre in lingua italiana.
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
    tools=[get_climate_seasonality, get_weather_forecast, search_flights],
    generate_content_config=types.GenerateContentConfig(
        temperature=0.3,
        max_output_tokens=4096,
    ),
)
