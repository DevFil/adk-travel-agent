"""Gestione dello stato del viaggio (TripState) per la sessione Google ADK."""

from typing import Any, Dict, List, Optional
from google.adk.tools import ToolContext


INITIAL_TRIP_STATE: Dict[str, Any] = {
    "origin": None,              
    "destination": None,           
    "start_date": None,         
    "duration_days": None,       
    "budget_eur": None,        
    "travelers_count": 1,         
    "interests": [],                # es. ["cultura", "mare", "cibo"]
    "status": "DISCOVERY",          # DISCOVERY | DESTINATION_CHOICE | ITINERARY_DRAFTING | COMPLETED
    "destination_options": [],      # opzioni suggerite dal Destination Advisor
    "itinerary": {},                # itinerario giorno per giorno
}


def get_trip_state(tool_context: ToolContext) -> Dict[str, Any]:
    """Recupera lo stato attuale del viaggio dalla sessione ADK, inizializzandolo se assente."""
    if "trip" not in tool_context.state:
        tool_context.state["trip"] = dict(INITIAL_TRIP_STATE)
    return tool_context.state["trip"]


def update_trip_details(
    origin: Optional[str] = None,
    destination: Optional[str] = None,
    start_date: Optional[str] = None,
    duration_days: Optional[int] = None,
    budget_eur: Optional[float] = None,
    travelers_count: Optional[int] = None,
    interests: Optional[List[str]] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Salva o aggiorna i dettagli e le preferenze del viaggio nello stato di sessione.

    Usa questo tool ogni volta che l'utente esprime preferenze su date, budget, destinazione,
    città di partenza o interessi.

    Args:
        origin: Città o aeroporto di partenza (es. 'Verona', 'Bologna').
        destination: Città o paese di destinazione desiderato.
        start_date: Periodo, mese o data di partenza (es. 'Maggio 2026' o '2026-05-15').
        duration_days: Numero di giorni di durata del viaggio (es. 4).
        budget_eur: Budget totale massimo a disposizione in Euro (es. 600).
        travelers_count: Numero di persone/viaggiatori (es. 2).
        interests: Lista di interessi o stile di viaggio (es. ['musei', 'mare', 'cibo locale']).
    """
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}

    trip = get_trip_state(tool_context)

    if origin is not None:
        trip["origin"] = origin
    if destination is not None:
        trip["destination"] = destination
    if start_date is not None:
        trip["start_date"] = start_date
    if duration_days is not None:
        trip["duration_days"] = duration_days
    if budget_eur is not None:
        trip["budget_eur"] = budget_eur
    if travelers_count is not None:
        trip["travelers_count"] = travelers_count
    if interests is not None:
        new_items = []
        if isinstance(interests, list):
            new_items = [str(x).strip() for x in interests if str(x).strip()]
        elif isinstance(interests, str):
            clean = interests.strip("[]\"'")
            new_items = [x.strip(" \"'") for x in clean.split(",") if x.strip(" \"'")]
        current = set(trip.get("interests") or [])
        current.update(new_items)
        trip["interests"] = list(current)

    # cosa manca ancora?
    missing = []
    if not trip.get("destination"):
        missing.append("destinazione")
    if not trip.get("origin"):
        missing.append("città di partenza")
    if not trip.get("start_date"):
        missing.append("periodo o data di partenza")
    if not trip.get("duration_days"):
        missing.append("durata in giorni")
    if not trip.get("budget_eur"):
        missing.append("budget stimato")

    return {
        "ok": True,
        "saved_trip": trip,
        "missing_fields": missing,
        "message": f"Dettagli viaggio salvati con successo. Campi ancora da raccogliere: {', '.join(missing) if missing else 'nessuno (profilo completo!)'}"
    }


def view_trip_summary(tool_context: Optional[ToolContext] = None) -> Dict[str, Any]:
    """Visualizza il riepilogo dello stato attuale del viaggio e le preferenze raccolte."""
    if tool_context is None:
        return {"ok": False, "error": "ToolContext non disponibile"}
    return {"ok": True, "trip": get_trip_state(tool_context)}
