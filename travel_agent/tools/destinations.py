"""Ricerca aggregata e deterministica per il Destination Advisor."""

from typing import Any, Dict, List, Optional

from google.adk.tools import ToolContext

from .flights import (
    get_searchapi_account_usage,
    search_best_flight,
    searchapi_preflight_error,
)
from ..dates import parse_iso_date
from ..state import _destination_key
from .explore import EXPLORE_STATE_KEY
from .weather import get_climate_seasonality


def _explore_estimate(destination: Dict[str, Any], explored: Dict[str, Any]) -> Dict[str, Any]:
    """Volo stimato da Google Travel Explore, nella forma del miglior volo di search_best_flight."""
    return {
        "ok": True,
        "source": "google_travel_explore",
        "destination": destination.get("airport"),
        "departure_date": explored.get("departure_date"),
        "return_date": explored.get("return_date"),
        "best_price_per_person_eur": destination.get("price_per_person_eur"),
        "best_airline": destination.get("airline"),
        "best_departure_airport": destination.get("departure_airport"),
        "stops": destination.get("stops"),
    }


def research_destinations(
    cities: List[str],
    origins: List[str],
    period: Optional[str] = None,
    duration_days: Optional[int] = None,
    passengers: Optional[int] = None,
    budget_per_person_eur: Optional[float] = None,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Confronta 2-3 città per clima, volo e budget.

    Per le città già trovate con `explore_destinations` usa il loro prezzo senza nuove ricerche voli.

    Args:
        cities: 2-3 città candidate (nomi completi, come in explore_destinations).
        origins: Città di partenza.
        period: Data di partenza YYYY-MM-DD.
        duration_days: Durata del viaggio in giorni.
        passengers: Numero di viaggiatori.
        budget_per_person_eur: Budget per persona.
    """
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

    start = parse_iso_date(period)
    if start is None:
        return {"ok": False, "error": f"Data di partenza '{period}' non valida: usa il formato YYYY-MM-DD."}
    month = start.month

    origin_city = ", ".join(dict.fromkeys(origin.strip() for origin in origins if origin.strip()))
    explored = (tool_context.state.get(EXPLORE_STATE_KEY) or {}) if tool_context is not None else {}
    estimates = {
        _destination_key(item.get("city")): _explore_estimate(item, explored)
        for item in explored.get("destinations") or []
        if isinstance(item, dict)
    }
    options = []
    warnings: List[str] = []
    flight_blocker = None
    if origin_city and any(_destination_key(city) not in estimates for city in candidates):
        flight_blocker = searchapi_preflight_error(get_searchapi_account_usage())
        if flight_blocker:
            warnings.append(flight_blocker["error"])
    for city in candidates:
        climate = get_climate_seasonality(city=city, month=month)
        estimate = estimates.get(_destination_key(city))
        flight = estimate or flight_blocker or (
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
        flight_text = (
            f"{flight.get('best_airline')} da {flight.get('best_departure_airport')}, "
            f"{price}€ A/R per persona "
            f"({flight.get('departure_date')}–{flight.get('return_date')})"
            + (", stima Google Explore" if estimate else "")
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
                # Solo le quotazioni di search_flights: la stima di Explore non è
                # un volo selezionabile e va verificata dopo la scelta della meta.
                "flight_quote": (
                    flight
                    if flight.get("ok") and isinstance(price, (int, float)) and not estimate
                    else None
                ),
                "_price": price if isinstance(price, (int, float)) else None,
                "budget_fit": budget_fit,
                "_climate_score": rainy_days if isinstance(rainy_days, (int, float)) else 30,
                "_combined_score": (rainy_days if isinstance(rainy_days, (int, float)) else 30) * 5
                + (price if isinstance(price, (int, float)) else 1000),
            }
        )

    priced_options = [option for option in options if option["_price"] is not None]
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
        option.pop("_price", None)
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
        # Dati strutturati per la UI e per il prompt del coordinatore; il confronto
        # testuale restituito al coordinatore lo scrive l'advisor.
        tool_context.state["destination_advice"] = advice
    return advice
