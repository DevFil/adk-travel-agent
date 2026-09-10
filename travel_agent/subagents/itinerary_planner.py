"""Itinerary Planner — Variante A: Agent-as-a-Tool (single_turn).

Riceve destinazione, durata, date e interessi dal Travel Coordinator e restituisce
un itinerario strutturato giorno per giorno (mattina / pomeriggio / sera),
adattando le attività alle previsioni meteo e alle attrazioni reali trovate via API.
"""

from datetime import datetime
from google.adk.agents import Agent
from google.genai import types

from ..model import get_model
from ..tools.places import search_attractions
from ..tools.weather import get_weather_forecast, get_climate_seasonality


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

    return f"""Sei l'Itinerary Planner', il pianificatore specialistico di itinerari di viaggio day-by-day.

CONTESTO TEMPORALE CORRENTE:
- Data odierna reale: {today_str} (formato ISO: {iso_date}).

IL TUO OBIETTIVO:
Costruire un itinerario dettagliato giorno per giorno per la destinazione e il periodo indicati,
organizzando le attività in fasce orarie (mattina, pomeriggio, sera) in modo logico e piacevole.

REGOLE OPERATIVE:
1. Usa il tool `search_attractions` per trovare attrazioni reali nella destinazione.
   Chiamalo UNA VOLTA per ogni categoria rilevante agli interessi dell'utente (es. "cultura", "gastronomia", "panorami_natura").
   NON chiamarlo più di 3 volte in totale.

2. Usa il tool `get_weather_forecast` se la partenza è entro 14 giorni da {iso_date},
   altrimenti usa `get_climate_seasonality` per sapere le condizioni attese nel periodo.
   Adatta l'itinerario: se piove, sposta le visite outdoor al pomeriggio o sostituiscile con musei al chiuso.

3. Struttura l'itinerario con questo formato per ciascun giorno:
   - **Giorno N – [Data o Giorno della settimana]**
     - 🌅 Mattina: [attività]
     - ☀️ Pomeriggio: [attività]
     - 🌙 Sera: [attività / cena consigliata]

4. Ogni giorno deve includere:
   - Almeno un'attrazione o luogo reale trovato dal tool (con nome specifico).
   - Un suggerimento per il pranzo o la cena (zona/tipo di locale, non inventare nomi di ristoranti).
   - Una nota pratica se utile (orari, prenotazione consigliata, distanza a piedi).

5. Ragruppa le attrazioni per area geografica/quartiere per minimizzare gli spostamenti.

6. Alla fine dell'itinerario, aggiungi una sezione **💰 Stima Costi Attività** con:
   - Costo biglietti attrazioni principali (indicativo in EUR).
   - Stima spesa media pasti al giorno per persona.

7. Sii entusiasta, pratico e ben formattato. Rispondi sempre in italiano.
   NON inventare nomi di attrazioni non trovate dal tool: usa solo quelle reali.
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
    tools=[search_attractions, get_weather_forecast, get_climate_seasonality],
    generate_content_config=types.GenerateContentConfig(
        temperature=0.4,
        max_output_tokens=8192,
    ),
)
