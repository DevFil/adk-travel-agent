"""Costruzione aggregata e limitata di un itinerario."""

from typing import Any, Dict, List, Literal, Optional, Tuple

from google.adk.tools import ToolContext

from ..dates import parse_iso_date
from .places import AttractionCategory, PlaceCategory, search_attractions
from .weather import get_climate_seasonality

Slot = Literal["morning", "afternoon", "evening"]


def build_itinerary(
    destination: str,
    period: Optional[str],
    duration_days: int,
    interests: Optional[List[str]] = None,
    categories: Optional[List[PlaceCategory]] = None,
    avoid_categories: Optional[List[AttractionCategory]] = None,
    budget_per_person_eur: Optional[float] = None,
    travelers_count: int = 1,
    requested_changes: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Crea e salva un itinerario usando una ricerca POI e una ricerca climatica.

    Args:
        destination: Città del viaggio.
        period: Data di partenza YYYY-MM-DD.
        duration_days: Numero di giorni dell'itinerario.
        interests: Interessi dell'utente, da ricordare nel viaggio.
        categories: Tipi di luoghi da cercare, scelti in base agli interessi; vuoto = tutti.
        avoid_categories: Tipi di attrazione da escludere (es. ["cultura"] per evitare i musei).
        requested_changes: Richieste dell'utente da annotare nel piano.
    """
    del budget_per_person_eur, travelers_count
    if not period and tool_context is not None:
        period = (tool_context.state.get("trip") or {}).get("start_date")
    days_count = max(1, min(int(duration_days), 14))
    interests = [str(value).strip() for value in (interests or []) if str(value).strip()]

    places = search_attractions(city=destination, categories=list(categories or []))
    if not places.get("ok"):
        return places

    start = parse_iso_date(period)
    climate = (
        get_climate_seasonality(city=destination, month=start.month)
        if start is not None
        else {"ok": False, "error": "Data di partenza assente o non in formato YYYY-MM-DD"}
    )
    attractions = places.get("attractions") or []
    if avoid_categories:
        kept = [attraction for attraction in attractions if attraction.get("category") not in avoid_categories]
        if kept:
            attractions = kept
    dining_options = [
        attraction
        for attraction in attractions
        if attraction.get("category") == "gastronomia"
    ]
    visit_attractions = [
        attraction
        for attraction in attractions
        if attraction.get("category") != "gastronomia"
    ]
    if not visit_attractions:
        return {"ok": False, "error": f"Nessuna attrazione trovata a {destination}"}

    days = []
    selected_names = set()
    activity_cost = 0.0
    for day_number in range(1, days_count + 1):
        morning = visit_attractions[((day_number - 1) * 2) % len(visit_attractions)]
        afternoon = visit_attractions[((day_number - 1) * 2 + 1) % len(visit_attractions)]
        for attraction in (morning, afternoon):
            if attraction["name"] not in selected_names:
                selected_names.add(attraction["name"])
                activity_cost += float(attraction.get("approx_ticket_eur") or 0)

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
        "destination": places.get("city") or destination,
        "days": days,
        "activity_cost_eur_per_person": round(activity_cost, 2),
        "meals_eur_per_person_per_day": 35.0,
        "notes": notes,
        "attractions": attractions,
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


def find_places(category: PlaceCategory, tool_context: Optional[ToolContext] = None) -> Dict[str, Any]:
    """Cerca luoghi reali nella meta del viaggio, per proporre alternative all'utente.

    Args:
        category: Tipo di luogo da cercare.
    """
    state = tool_context.state if tool_context is not None else {}
    destination = (state.get("trip") or {}).get("destination") or (state.get("itinerary_plan") or {}).get("destination")
    if not destination:
        return {"ok": False, "error": "Destinazione non ancora definita."}
    places = search_attractions(city=destination, categories=[category])
    if not places.get("ok"):
        return places
    results = [
        {
            "name": item.get("name"),
            "category": item.get("category"),
            "neighborhood": item.get("neighborhood"),
            "approx_ticket_eur": item.get("approx_ticket_eur"),
        }
        for item in (places.get("attractions") or [])[:10]
    ]
    return {"ok": True, "destination": destination, "category": category, "places": results}
