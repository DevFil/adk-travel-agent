"""Costruzione aggregata e limitata di un itinerario."""

import re
from typing import Any, Dict, List, Optional

from google.adk.tools import ToolContext

from .destinations import _month_from_period
from .places import search_attractions
from .weather import get_climate_seasonality


def build_itinerary(
    destination: str,
    period: Optional[str],
    duration_days: int,
    interests: Optional[List[str]] = None,
    budget_per_person_eur: Optional[float] = None,
    travelers_count: int = 1,
    requested_changes: Optional[str] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Crea e salva un itinerario usando una ricerca POI e una ricerca climatica."""
    del budget_per_person_eur, travelers_count
    if not period and tool_context is not None:
        period = (tool_context.state.get("trip") or {}).get("start_date")
    days_count = max(1, min(int(duration_days), 14))
    interests = [str(value).strip() for value in (interests or []) if str(value).strip()]
    change_text = str(requested_changes or "")
    preference_categories = list(interests)
    if re.search(r"citt|quartier|architett|vita\s+locale|street", change_text, re.IGNORECASE):
        preference_categories.append("città e quartieri")
    if re.search(r"parc|natur|mare|panoram", change_text, re.IGNORECASE):
        preference_categories.append("parchi e natura")
    if re.search(r"cib|food|gastr|ristor|mang", change_text, re.IGNORECASE):
        preference_categories.append("gastronomia e street food")

    if preference_categories:
        places = search_attractions(city=destination, categories=preference_categories)
    else:
        places = search_attractions(city=destination)
    if not places.get("ok"):
        return places

    month = _month_from_period(period)
    climate = (
        get_climate_seasonality(city=destination, month=month)
        if month is not None
        else {"ok": False, "error": "Mese non riconosciuto"}
    )
    attractions = places.get("attractions") or []
    avoid_museums = bool(
        re.search(
            r"(?:meno|minim|evita|evitare|senza|non\s+mi\s+piac)[^.!?]{0,35}"
            r"(?:muse|galler|arte)|(?:muse|galler|arte)[^.!?]{0,35}(?:meno|evita|non)",
            change_text,
            re.IGNORECASE,
        )
    )
    if avoid_museums:
        non_museum_attractions = [
            attraction
            for attraction in attractions
            if not re.search(
                r"muse|museum|gallery|galler|centre?\s+d['’]?art|centro\s+d['’]?arte",
                str(attraction.get("name") or ""),
                re.IGNORECASE,
            )
        ]
        if non_museum_attractions:
            attractions = non_museum_attractions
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
    }
    if tool_context is not None:
        if interests:
            trip = dict(tool_context.state.get("trip") or {})
            trip["interests"] = interests
            tool_context.state["trip"] = trip
        tool_context.state["itinerary_plan"] = plan
        tool_context.actions.skip_summarization = True
    return plan
