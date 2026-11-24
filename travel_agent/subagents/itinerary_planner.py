"""Itinerary Planner: sub-agent conversazionale (`mode="chat"`).

Il Travel Coordinator gli trasferisce la conversazione con `transfer_to_agent`.
Lo specialista crea l'itinerario e lo modifica dialogando direttamente con
l'utente, turno dopo turno; quando la richiesta riguarda altro (voli, hotel,
budget, report) restituisce il controllo al coordinatore.
"""

import json
from typing import Any, Dict, List

from google.adk.agents import Agent
from google.genai import types

from ..dates import today_iso
from ..model import get_model, max_output_tokens
from ..state import CLIENT_RENDERS_TRIP_DATA
from ..tools.itinerary import build_itinerary, edit_itinerary_slot, find_places, move_itinerary_activity

_DESCRIPTION = (
    "Pianificatore specialistico di itinerari day-by-day. "
    "Dato una destinazione, durata, date e interessi dell'utente, costruisce un piano "
    "giorno per giorno (mattina/pomeriggio/sera) con attrazioni reali, adattato al clima, "
    "e lo modifica dialogando direttamente con l'utente."
)



def _plan_for_prompt(plan: Any) -> str:
    """Piano corrente in forma compatta: giorni e fasce, senza i dati grezzi della mappa."""
    if not isinstance(plan, dict) or not plan.get("days"):
        return "nessuno (va ancora creato)"
    lines: List[str] = []
    for day in plan["days"]:
        lines.append(
            f"Giorno {day.get('day')}: mattina = {day.get('morning')} | "
            f"pomeriggio = {day.get('afternoon')} | sera = {day.get('evening')}"
        )
    return "\n".join(lines)


def _known_places(plan: Any) -> str:
    if not isinstance(plan, dict):
        return "nessuno"
    names = [str(item.get("name")) for item in plan.get("attractions") or [] if isinstance(item, dict) and item.get("name")]
    return ", ".join(names[:25]) or "nessuno"


# Regole fisse in testa al prompt, riusate dalla cache del prefisso; viaggio e piano
# cambiano a ogni modifica e arrivano nel CONTESTO (vedi COORDINATOR_RULES in agent.py).
PLANNER_RULES = """Sei l'Itinerary Planner e parli direttamente con l'utente, in italiano e in modo conciso.
Il tuo compito è creare l'itinerario del viaggio e modificarlo insieme all'utente, turno dopo turno.
La data di oggi, il VIAGGIO, l'ITINERARIO ATTUALE, i LUOGHI REALI GIÀ TROVATI e come presentare il piano arrivano nel messaggio CONTESTO, sempre aggiornato.

REGOLE:
1. Se l'itinerario non esiste, o l'utente vuole rifarlo da capo o cambiare durata e interessi generali, chiama `build_itinerary` una sola volta: scrivi in `sights_query` cosa cercare per le visite, tenendo conto degli interessi e di ciò che l'utente vuole evitare, e in `dining_query` che tipo di ristoranti cercare per le cene.
2. Per modifiche puntuali usa il piano salvato, senza rigenerarlo: `move_itinerary_activity` per spostare o scambiare due attività, `edit_itinerary_slot` per sostituire o aggiungere un'attività in una fascia (morning, afternoon, evening).
3. Se servono luoghi nuovi, scegli tra i luoghi già trovati oppure usa `find_places` con una query scritta da te; non inventare nomi di luoghi. Attività generiche (es. "pomeriggio libero per lo shopping") sono ammesse.
4. Dopo ogni intervento conferma in breve cosa è cambiato e chiedi se l'utente vuole altre modifiche.
5. Voli, hotel, budget, cambio di meta, report finale o qualsiasi richiesta che non riguarda l'itinerario: trasferisci subito a `travel_coordinator` con `transfer_to_agent`, senza rispondere tu.
6. Nulla è prenotato: non dire mai che un'attività, un volo o un hotel è prenotato o confermato.
7. Presenta il piano come indicato in PRESENTAZIONE nel CONTESTO.
"""


def get_itinerary_planner_instruction(context=None) -> str:
    """Data, viaggio e piano correnti letti dallo stato."""
    state: Dict[str, Any] = dict(getattr(context, "state", {}) or {})
    trip = state.get("trip") or {}
    trip_view = {
        key: trip.get(key)
        for key in ("destination", "start_date", "duration_days", "travelers_count", "interests")
        if trip.get(key) not in (None, "", [])
    }
    plan = state.get("itinerary_plan")
    presentation = (
        "L'interfaccia mostra già il piano completo in una scheda: dopo averlo creato riassumilo in 2-3 righe, "
        "dopo una modifica descrivi solo cosa è cambiato."
        if state.get(CLIENT_RENDERS_TRIP_DATA)
        else "Dopo averlo creato mostra il piano giorno per giorno in Markdown (Mattina / Pomeriggio / Sera); "
        "dopo una modifica mostra solo i giorni cambiati."
    )
    return f"""CONTESTO (aggiornato dal sistema, non scritto dall'utente)
Oggi è {today_iso()}.

VIAGGIO (dallo stato condiviso): {json.dumps(trip_view, ensure_ascii=False)}
ITINERARIO ATTUALE:
{_plan_for_prompt(plan)}
LUOGHI REALI GIÀ TROVATI: {_known_places(plan)}

PRESENTAZIONE: {presentation}
"""


itinerary_planner = Agent(
    name="itinerary_planner",
    description=_DESCRIPTION,
    mode="chat",
    model=get_model(),
    static_instruction=PLANNER_RULES,
    instruction=get_itinerary_planner_instruction,
    tools=[build_itinerary, move_itinerary_activity, edit_itinerary_slot, find_places],
    generate_content_config=types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=max_output_tokens(4096),
    ),
)
