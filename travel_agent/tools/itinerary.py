"""Costruzione aggregata e limitata di un itinerario."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Literal, Optional, Tuple

from google.adk.tools import ToolContext

from ..dates import parse_iso_date
from .places import search_places
from .weather import get_climate_seasonality

Slot = Literal["morning", "afternoon", "evening"]


def build_itinerary(
    destination: str,
    period: Optional[str],
    duration_days: int,
    sights_query: str,
    dining_query: Optional[str] = None,
    interests: Optional[List[str]] = None,
    budget_per_person_eur: Optional[float] = None,
    travelers_count: int = 1,
    requested_changes: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Crea e salva un itinerario usando le ricerche di luoghi su Google Maps e una ricerca climatica.

    Args:
        destination: Città del viaggio.
        period: Data di partenza YYYY-MM-DD.
        duration_days: Numero di giorni dell'itinerario.
        sights_query: Cosa cercare su Google Maps per le visite di mattina e pomeriggio, scritto
            in base agli interessi e a ciò che l'utente vuole evitare (es. "musei e monumenti storici").
        dining_query: Che ristoranti cercare per le cene (es. "trattorie tipiche"); vuoto = nessuna cena specifica.
        interests: Interessi dell'utente, da ricordare nel viaggio.
        requested_changes: Richieste dell'utente da annotare nel piano.
    """
    del budget_per_person_eur, travelers_count
    if not period and tool_context is not None:
        period = (tool_context.state.get("trip") or {}).get("start_date")
    days_count = max(1, min(int(duration_days), 14))
    interests = [str(value).strip() for value in (interests or []) if str(value).strip()]

    # Il ruolo di un luogo (visita o cena) viene dalla ricerca che lo ha trovato, non da una classificazione.
    with ThreadPoolExecutor(max_workers=2) as executor:
        sights_future = executor.submit(search_places, city=destination, query=sights_query, dining=False)
        dining_future = (
            executor.submit(search_places, city=destination, query=dining_query, dining=True)
            if dining_query and str(dining_query).strip()
            else None
        )
        sights = sights_future.result()
        dining = dining_future.result() if dining_future is not None else {}
    if not sights.get("ok"):
        return sights

    start = parse_iso_date(period)
    climate = (
        get_climate_seasonality(city=destination, month=start.month)
        if start is not None
        else {"ok": False, "error": "Data di partenza assente o non in formato YYYY-MM-DD"}
    )
    visit_attractions = sights.get("places") or []
    dining_options = (dining.get("places") or []) if dining.get("ok") else []
    if not visit_attractions:
        return {"ok": False, "error": f"Nessun luogo trovato a {destination} per \"{sights_query}\""}

    days = []
    for day_number in range(1, days_count + 1):
        morning = visit_attractions[((day_number - 1) * 2) % len(visit_attractions)]
        afternoon = visit_attractions[((day_number - 1) * 2 + 1) % len(visit_attractions)]
        neighborhood = (
            morning.get("neighborhood") or afternoon.get("neighborhood") or "centro"
        )
        if dining_options:
            dinner = dining_options[(day_number - 1) % len(dining_options)]
            evening = (
                f"Cena da {dinner['name']} "
                f"({dinner.get('neighborhood') or neighborhood})."
            )
        else:
            evening = f"Passeggiata e cena di cucina locale in zona {neighborhood}."
        days.append(
            {
                "day": day_number,
                "label": f"Giorno {day_number}",
                "morning": (
                    f"Visita {morning['name']} "
                    f"({morning.get('neighborhood') or 'centro'})."
                ),
                "afternoon": (
                    f"Visita {afternoon['name']} "
                    f"({afternoon.get('neighborhood') or 'centro'})."
                ),
                "evening": evening,
                "practical_note": "Verificare orari e prenotare in anticipo le attrazioni a pagamento.",
            }
        )

    notes = []
    if climate.get("ok"):
        notes.append(
            f"Clima medio: {climate.get('average_min_temp_c')}-{climate.get('average_max_temp_c')}°C, "
            f"circa {climate.get('average_rainy_days')} giorni di pioggia nel mese."
        )
    if requested_changes:
        notes.append(f"Richiesta utente da considerare: {requested_changes}")
    notes.append("Stima parziale: alloggio e trasporti locali non inclusi.")

    plan = {
        "destination": sights.get("city") or destination,
        "days": days,
        "meals_eur_per_person_per_day": 35.0,
        "notes": notes,
        "attractions": visit_attractions + dining_options,
    }
    if tool_context is not None:
        # Durata e interessi del piano diventano i vincoli del viaggio (es. "facciamo 5 giorni").
        trip = dict(tool_context.state.get("trip") or {})
        trip["duration_days"] = days_count
        if interests:
            trip["interests"] = interests
        tool_context.state["trip"] = trip
        # Niente skip_summarization: è il planner stesso a presentare il piano all'utente.
        tool_context.state["itinerary_plan"] = plan
    return plan


# ==============================================================================
# Modifiche puntuali, richieste dall'utente nel dialogo con l'Itinerary Planner
# ==============================================================================

def _saved_plan(tool_context: Optional[ToolContext]) -> Optional[Dict[str, Any]]:
    if tool_context is None:
        return None
    plan = tool_context.state.get("itinerary_plan")
    if not isinstance(plan, dict) or not plan.get("days"):
        return None
    return {**plan, "days": [dict(day) for day in plan["days"]]}


def _locate(plan: Dict[str, Any], day: Any, slot: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """Restituisce (giorno, chiave fascia, errore) per un riferimento giorno/fascia."""
    slot_key = str(slot or "").strip()
    if slot_key not in ("morning", "afternoon", "evening"):
        return None, None, f"Fascia '{slot}' non valida: usa morning, afternoon o evening."
    try:
        day_number = int(day)
    except (TypeError, ValueError):
        return None, None, f"Giorno '{day}' non valido."
    target = next((d for d in plan["days"] if d.get("day") == day_number), None)
    if target is None:
        return None, None, f"Il piano ha {len(plan['days'])} giorni: il giorno {day_number} non esiste."
    return target, slot_key, None


def edit_itinerary_slot(
    day: int,
    slot: Slot,
    activity: str,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Sostituisce l'attività di una fascia oraria in un giorno dell'itinerario salvato.

    Args:
        day: Numero del giorno (1 = primo giorno).
        slot: Fascia oraria del giorno.
        activity: Nuova attività scritta per esteso, es. "Visita Park Güell (Gràcia).".
    """
    plan = _saved_plan(tool_context)
    if plan is None:
        return {"ok": False, "error": "Non esiste ancora un itinerario: crealo prima con build_itinerary."}
    activity = str(activity or "").strip()
    if not activity:
        return {"ok": False, "error": "L'attività non può essere vuota."}
    target, slot_key, error = _locate(plan, day, slot)
    if error:
        return {"ok": False, "error": error}
    previous = target.get(slot_key)
    target[slot_key] = activity
    tool_context.state["itinerary_plan"] = plan
    return {
        "ok": True,
        "day": target["day"],
        "slot": slot_key,
        "previous_activity": previous,
        "new_activity": activity,
        "updated_day": target,
    }


def move_itinerary_activity(
    from_day: int,
    from_slot: Slot,
    to_day: int,
    to_slot: Slot,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Sposta un'attività in un altro giorno o fascia scambiandola con quella presente lì.

    Args:
        from_day: Giorno di partenza dell'attività da spostare.
        from_slot: Fascia di partenza.
        to_day: Giorno di destinazione.
        to_slot: Fascia di destinazione.
    """
    plan = _saved_plan(tool_context)
    if plan is None:
        return {"ok": False, "error": "Non esiste ancora un itinerario: crealo prima con build_itinerary."}
    source, source_key, error = _locate(plan, from_day, from_slot)
    if error:
        return {"ok": False, "error": error}
    target, target_key, error = _locate(plan, to_day, to_slot)
    if error:
        return {"ok": False, "error": error}
    source[source_key], target[target_key] = target.get(target_key), source.get(source_key)
    tool_context.state["itinerary_plan"] = plan
    return {
        "ok": True,
        "moved": {"day": target["day"], "slot": target_key, "activity": target[target_key]},
        "swapped_with": {"day": source["day"], "slot": source_key, "activity": source[source_key]},
    }


def find_places(query: str, tool_context: Optional[ToolContext] = None) -> Dict[str, Any]:
    """Cerca luoghi reali nella meta del viaggio, per proporre alternative all'utente.

    Args:
        query: Cosa cercare su Google Maps, es. "musei di arte contemporanea" o "ristoranti di pesce".
    """
    state = tool_context.state if tool_context is not None else {}
    destination = (state.get("trip") or {}).get("destination") or (state.get("itinerary_plan") or {}).get("destination")
    if not destination:
        return {"ok": False, "error": "Destinazione non ancora definita."}
    places = search_places(city=destination, query=query)
    if not places.get("ok"):
        return places
    results = [
        {
            "name": item.get("name"),
            "type": item.get("type"),
            "neighborhood": item.get("neighborhood"),
            "rating": item.get("rating"),
        }
        for item in (places.get("places") or [])[:10]
    ]
    return {"ok": True, "destination": destination, "query": query, "places": results}
