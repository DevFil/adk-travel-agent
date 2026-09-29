"""Ricerca aggregata e deterministica per il Destination Advisor."""

from typing import Any, Dict, List, Optional

from google.adk.tools import ToolContext

from .flights import (
    get_searchapi_account_usage,
    search_best_flight,
    searchapi_preflight_error,
)
from .weather import MONTH_MAP, get_climate_seasonality


def _month_from_period(period: Optional[str]) -> Optional[int]:
    if not period:
        return None
    normalized = str(period).strip().casefold()
    for month_name, month_number in MONTH_MAP.items():
        if month_name in normalized:
            return month_number
    for token in normalized.replace("/", " ").replace("-", " ").split():
        if token.isdigit() and 1 <= int(token) <= 12:
            return int(token)
    return None


def research_destinations(
    cities: List[str],
    origins: List[str],
    period: Optional[str] = None,
    duration_days: Optional[int] = None,
    passengers: Optional[int] = None,
    budget_per_person_eur: Optional[float] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Confronta 2-3 città e conclude l'advisor con un risultato strutturato."""
    trip = (tool_context.state.get("trip") or {}) if tool_context is not None else {}
    # I vincoli espliciti persistiti prevalgono sugli argomenti ricostruiti dal modello.
    period = trip.get("start_date") or period
    duration_days = trip.get("duration_days") or duration_days
    passengers = max(1, int(trip.get("travelers_count") or passengers or 1))
    origins = trip.get("origins") or origins or []
    if trip.get("budget_per_person_eur") is not None:
        budget_per_person_eur = trip["budget_per_person_eur"]
    candidates = list(dict.fromkeys(city.strip() for city in cities if city.strip()))[:3]
    if len(candidates) < 2:
        return {"ok": False, "error": "Servono almeno due città candidate"}

    month = _month_from_period(period)
    if month is None:
        return {"ok": False, "error": "Periodo senza un mese riconoscibile"}

    origin_city = ", ".join(dict.fromkeys(origin.strip() for origin in origins if origin.strip()))
    options = []
    warnings: List[str] = []
    flight_blocker = None
    if origin_city:
        flight_blocker = searchapi_preflight_error(get_searchapi_account_usage())
        if flight_blocker:
            warnings.append(flight_blocker["error"])
    for city in candidates:
        climate = get_climate_seasonality(city=city, month=month)
        flight = flight_blocker or (
            search_best_flight(
                origin_city=origin_city,
                destination_city=city,
                departure_date=period,
                passengers=passengers,
                duration_days=duration_days,
            )
            if origin_city
            else {"ok": False, "error": "Origine non indicata"}
        )
        if flight.get("terminal_for_turn") and flight_blocker is None:
            flight_blocker = flight
        if flight.get("error") and flight["error"] not in warnings:
            warnings.append(flight["error"])
        country = climate.get("country") or "N/D"
        rainy_days = climate.get("average_rainy_days")
        min_temp = climate.get("average_min_temp_c")
        max_temp = climate.get("average_max_temp_c")
        price = flight.get("best_price_per_person_eur")
        destination_codes = str(flight.get("destination") or "")
        iata = destination_codes.split(",", 1)[0] or None

        climate_text = (
            f"{min_temp}-{max_temp}°C, {rainy_days} giorni di pioggia medi"
            if climate.get("ok")
            else climate.get("error", "Clima non disponibile")
        )
        scope_note = (
            "; data campione, non minimo mensile"
            if flight.get("quote_scope") == "representative_period"
            else ""
        )
        flight_text = (
            f"{flight.get('best_airline')} da {flight.get('best_departure_airport')}, "
            f"{price}€ A/R per persona "
            f"({flight.get('departure_date')}–{flight.get('return_date')}{scope_note})"
            if flight.get("ok") and price is not None
            else flight.get("error", "Volo non disponibile")
        )
        if budget_per_person_eur is not None and price is not None:
            budget_fit = (
                f"Compatibile: restano {round(budget_per_person_eur - price, 2)}€ per alloggio, pasti e attività"
                if price <= budget_per_person_eur
                else f"Non compatibile: il solo volo supera il budget di {round(price - budget_per_person_eur, 2)}€"
            )
        else:
            budget_fit = "Non valutabile: prezzo del volo non disponibile"

        options.append(
            {
                "city": climate.get("city") or city,
                "country": country,
                "iata": iata,
                "why": f"Clima {str(climate.get('climate_category') or 'non disponibile').lower()} nel periodo scelto.",
                "climate": climate_text,
                "flight": flight_text,
                "flight_quote": (
                    flight
                    if flight.get("ok") and isinstance(price, (int, float))
                    else None
                ),
                "budget_fit": budget_fit,
                "_climate_score": rainy_days if isinstance(rainy_days, (int, float)) else 30,
                "_combined_score": (rainy_days if isinstance(rainy_days, (int, float)) else 30) * 5
                + (price if isinstance(price, (int, float)) else 1000),
            }
        )

    priced_options = [
        option
        for option in options
        if isinstance(
            (option.get("flight_quote") or {}).get("best_price_per_person_eur"),
            (int, float),
        )
    ]
    if priced_options:
        recommended = min(priced_options, key=lambda option: option["_combined_score"])
        selection_basis = "climate_and_flight_price"
        reason = "Miglior equilibrio tra piovosità media e prezzo del volo disponibile."
    else:
        recommended = min(options, key=lambda option: option["_climate_score"])
        selection_basis = "climate_only"
        reason = "Scelta basata soltanto sulla piovosità media: i prezzi dei voli non sono disponibili."
    for option in options:
        option.pop("_climate_score", None)
        option.pop("_combined_score", None)
    advice = {
        "options": options,
        "recommended_city": recommended["city"],
        "recommendation_reason": reason,
        "selection_basis": selection_basis,
        "search_criteria": {
            "origins": list(origins),
            "period": period,
            "month": month,
            "duration_days": duration_days,
            "passengers": passengers,
            "budget_per_person_eur": budget_per_person_eur,
        },
        "warnings": warnings,
    }
    if tool_context is not None:
        tool_context.state["destination_advice"] = advice
        tool_context.actions.skip_summarization = True
    return advice
