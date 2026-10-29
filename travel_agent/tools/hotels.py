"""Ricerca hotel in tempo reale tramite Google Hotels su SearchApi.io."""

import hashlib
import os
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from google.adk.tools import ToolContext

from . import _searchapi
from ..dates import parse_iso_date
from .airports import get_country_code
from .evaluation_fixtures import hotel_search_fixture


load_dotenv()

SEARCHAPI_HOTELS_KEY = os.getenv("SEARCHAPI_HOTELS_KEY") or os.getenv("SEARCHAPI_KEY", "")
_CACHE: _searchapi.QuoteCache = {}
_MAX_HOTEL_OPTIONS = 6
_PARSER_VERSION = "v2-before-taxes"


def _number(price: Any) -> Optional[float]:
    """Estrae un importo dai formati prezzo documentati e realmente osservati."""
    if isinstance(price, (int, float)):
        return round(float(price), 2)
    if not isinstance(price, dict):
        return None
    for key in (
        "extracted_price",
        "extracted_price_with_taxes",
        "extracted_price_before_taxes",
    ):
        value = price.get(key)
        if isinstance(value, (int, float)):
            return round(float(value), 2)
    return None


def _price_tax_status(price: Any) -> str:
    if isinstance(price, dict):
        if isinstance(price.get("extracted_price"), (int, float)) or isinstance(
            price.get("extracted_price_with_taxes"), (int, float)
        ):
            return "taxes_included_or_provider_total"
        if isinstance(price.get("extracted_price_before_taxes"), (int, float)):
            return "before_taxes"
    return "not_specified"


def _quote_snapshot(result: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "quote_id",
        "search_signature",
        "retrieved_at",
        "quote_scope",
        "source_period",
        "destination",
        "check_in_date",
        "check_out_date",
        "nights",
        "adults",
        "hotel_class",
        "best_hotel",
        "best_price_per_night_eur",
        "best_price_total_eur",
        "booking_status",
        "booking_note",
        "options",
    )
    return {key: deepcopy(result.get(key)) for key in keys if result.get(key) is not None}


def _store_quote(tool_context: Optional[ToolContext], result: Dict[str, Any]) -> None:
    if tool_context is None or not result.get("ok"):
        return
    current = _quote_snapshot(result)
    previous = tool_context.state.get("last_hotel_quote")
    if isinstance(previous, dict) and previous.get("quote_id") != current.get("quote_id"):
        criteria = ("destination", "check_in_date", "check_out_date", "adults", "hotel_class")
        changed = {
            field: {"previous": previous.get(field), "current": current.get(field)}
            for field in criteria
            if previous.get(field) != current.get(field)
        }
        comparison: Dict[str, Any] = {
            "same_search_criteria": not changed,
            "changed_criteria": changed,
        }
        old_price = previous.get("best_price_total_eur")
        new_price = current.get("best_price_total_eur")
        if isinstance(old_price, (int, float)) and isinstance(new_price, (int, float)):
            comparison["price_delta_total_eur"] = round(new_price - old_price, 2)
        result["comparison_to_previous"] = comparison
        tool_context.state["previous_hotel_quote"] = previous
        # google.adk.sessions.State supporta __setitem__, ma non pop/del.
        tool_context.state["selected_hotel_option"] = None
        tool_context.state["report_ready"] = False
    tool_context.state["last_hotel_quote"] = current


def search_hotels(
    destination: str,
    check_in_date: Optional[str] = None,
    check_out_date: Optional[str] = None,
    duration_days: Optional[int] = None,
    adults: Optional[int] = None,
    max_price_per_night_eur: Optional[float] = None,
    hotel_class: Optional[str] = None,
    free_cancellation: bool = False,
    tool_context: Optional[ToolContext] = None,
) -> Dict[str, Any]:
    """Cerca fino a sei hotel. Date YYYY-MM-DD; hotel_class accetta 2-5 separati da virgola."""
    destination = str(destination or "").strip()
    if not destination:
        return {"ok": False, "error": "Destinazione mancante per la ricerca hotel."}

    trip: Dict[str, Any] = {}
    if tool_context is not None:
        trip = tool_context.state.get("trip") or {}

    if hotel_class is None and trip.get("hotel_class"):
        hotel_class = trip.get("hotel_class")

    source_period = trip.get("start_date") or check_in_date
    if not source_period:
        return {"ok": False, "error": "Data di check-in mancante (YYYY-MM-DD)."}
    # Date: il modello le passa già in formato ISO.
    check_in_value = parse_iso_date(source_period)
    if check_in_value is None:
        return {"ok": False, "error": f"Data di check-in '{source_period}' non valida: usa il formato YYYY-MM-DD."}
    if check_in_value < date.today():
        return {"ok": False, "error": f"La data di check-in {check_in_value.isoformat()} è nel passato."}
    check_in = check_in_value.isoformat()

    if adults is None:
        adults = trip.get("travelers_count") or 1
    adults = int(adults)
    if not 1 <= adults <= 10:
        return {"ok": False, "error": "Il numero di adulti deve essere compreso tra 1 e 10."}

    if duration_days is None:
        duration_days = trip.get("duration_days")
    fixture = hotel_search_fixture(
        destination=destination,
        check_in_date=check_in,
        check_out_date=check_out_date,
        duration_days=max(1, int(duration_days or 1)),
        adults=adults,
        hotel_class=hotel_class,
    )
    if fixture is not None:
        _store_quote(tool_context, fixture)
        return _searchapi.slim_for_llm(fixture, "hotel")


    if check_out_date:
        check_out_value = parse_iso_date(check_out_date)
        if check_out_value is None:
            return {"ok": False, "error": f"Data di check-out '{check_out_date}' non valida: usa il formato YYYY-MM-DD."}
        check_out = check_out_value.isoformat()
        if check_out_value <= check_in_value:
            dur = max(2, int(trip.get("duration_days") or 4))
            nights = dur - 1
            check_out_value = check_in_value + timedelta(days=nights)
            check_out = check_out_value.isoformat()
        else:
            nights = (check_out_value - check_in_value).days
        duration_days = nights + 1
    else:
        if duration_days is None:
            duration_days = trip.get("duration_days")
        if duration_days is None:
            return {"ok": False, "error": "Durata mancante per calcolare il check-out."}
        duration_days = max(1, int(duration_days))
        nights = max(1, duration_days - 1)
        check_out = (check_in_value + timedelta(days=nights)).isoformat()

    quote_scope = "exact_or_derived_window"

    if max_price_per_night_eur is not None and max_price_per_night_eur <= 0:
        return {"ok": False, "error": "Il prezzo massimo per notte deve essere positivo."}

    normalized_class = None
    if hotel_class:
        values = [value.strip() for value in str(hotel_class).split(",") if value.strip()]
        if any(value not in {"2", "3", "4", "5"} for value in values):
            return {"ok": False, "error": "Le classi hotel ammesse sono 2, 3, 4 o 5."}
        normalized_class = ",".join(dict.fromkeys(values))

    criteria = {
        "destination": destination.casefold(),
        "check_in": check_in,
        "check_out": check_out,
        "adults": adults,
        "max_price": max_price_per_night_eur,
        "hotel_class": normalized_class,
        "free_cancellation": free_cancellation,
    }
    criteria_key = "|".join(f"{key}={value}" for key, value in criteria.items())
    cache_key = f"{_PARSER_VERSION}|{criteria_key}|{quote_scope}|{source_period}"
    cached = _searchapi.cache_get(_CACHE, cache_key)
    if cached:
        _store_quote(tool_context, cached)
        return _searchapi.slim_for_llm(cached, "hotel")

    if not SEARCHAPI_HOTELS_KEY:
        return _searchapi.missing_key_error("SEARCHAPI_KEY", "hotel")


    expected_cc = get_country_code(destination)
    params: Dict[str, Any] = {
        "engine": "google_hotels",
        "q": destination,
        "check_in_date": check_in,
        "check_out_date": check_out,
        "currency": "EUR",
        "hl": "it",
        "gl": expected_cc.lower() if expected_cc else "it",
        "adults": adults,
        "property_type": "hotel",
        "sort_by": "lowest_price",
        "api_key": SEARCHAPI_HOTELS_KEY,
    }
    if max_price_per_night_eur is not None:
        params["price_max"] = round(float(max_price_per_night_eur), 2)
    if normalized_class:
        params["hotel_class"] = normalized_class
    if free_cancellation:
        params["free_cancellation"] = True

    data, error = _searchapi.search(params, label="Hotels", timeout=15.0)
    if error:
        return error

    search_information = data.get("search_information") or {}
    if search_information.get("is_location_fallback"):
        return {
            "ok": False,
            "location_fallback": True,
            "error": "Il provider ha restituito strutture fuori dalla destinazione richiesta; risultati scartati.",
        }

    options = []
    seen_hotels = set()
    for item in data.get("properties") or []:
        hotel_key = str(item.get("name") or "").strip().casefold()
        if hotel_key and hotel_key in seen_hotels:
            continue
        seen_hotels.add(hotel_key)
        offers = [offer for offer in (item.get("offers") or []) if isinstance(offer, dict)]
        priced_offers = []
        for candidate_offer in offers:
            offer_per_night = _number(candidate_offer.get("price_per_night"))
            offer_total = _number(candidate_offer.get("total_price"))
            if offer_per_night is None and offer_total is not None:
                offer_per_night = round(offer_total / nights, 2)
            if offer_total is None and offer_per_night is not None:
                offer_total = round(offer_per_night * nights, 2)
            if offer_per_night is not None and offer_total is not None:
                priced_offers.append((offer_total, offer_per_night, candidate_offer))

        selected_offer = min(priced_offers, default=None, key=lambda value: value[0])
        raw_per_night = item.get("price_per_night")
        raw_total = item.get("total_price")
        per_night = _number(raw_per_night)
        total = _number(raw_total)
        if per_night is None and selected_offer:
            per_night = selected_offer[1]
            raw_per_night = selected_offer[2].get("price_per_night")
        if total is None and selected_offer:
            total = selected_offer[0]
            raw_total = selected_offer[2].get("total_price")
        if per_night is None and total is not None:
            per_night = round(total / nights, 2)
        if total is None and per_night is not None:
            total = round(per_night * nights, 2)
        if per_night is None or total is None:
            continue

        free_cancel_values = [offer.get("has_free_cancellation") for offer in offers]
        has_free_cancellation = (
            any(value is True for value in free_cancel_values)
            if free_cancel_values
            else None
        )
        offer = selected_offer[2] if selected_offer else None
        img_url = None
        images = item.get("images")
        if isinstance(images, list) and images:
            first_img = images[0]
            if isinstance(first_img, dict):
                img_url = first_img.get("thumbnail") or first_img.get("original_image")
            elif isinstance(first_img, str):
                img_url = first_img
        if not img_url:
            img_url = item.get("thumbnail") or item.get("image") or item.get("photo")

        # Fallback elegante su Unsplash se il provider non include immagini dirette
        if not img_url:
            img_url = "https://images.unsplash.com/photo-1566073771259-6a8506099945?w=600&auto=format&fit=crop&q=80"

        hotel_name_clean = item.get("name") or "Hotel"
        hotel_city_clean = item.get("city") or destination
        hotel_link = (offer.get("link") if offer else None) or item.get("link")
        if not hotel_link:
            hotel_link = f"https://www.google.com/travel/hotels?q={hotel_name_clean.replace(' ', '+')}+{hotel_city_clean.replace(' ', '+')}"

        gps = item.get("gps_coordinates") or {}
        hotel_lat = gps.get("latitude")
        hotel_lon = gps.get("longitude")

        options.append(
            {
                "name": item.get("name") or "Struttura senza nome",
                "city": item.get("city"),
                "country": item.get("country"),
                "hotel_class": item.get("extracted_hotel_class"),
                "rating": item.get("rating"),
                "reviews": item.get("reviews"),
                "price_per_night_eur": per_night,
                "price_total_eur": total,
                "price_tax_status": _price_tax_status(raw_total or raw_per_night),
                "has_free_cancellation": has_free_cancellation,
                "offer_source": offer.get("source") if offer else None,
                "link": hotel_link,
                "image": img_url,
                "property_token": item.get("property_token"),
                "latitude": hotel_lat,
                "longitude": hotel_lon,
            }
        )
        if len(options) >= _MAX_HOTEL_OPTIONS:
            break

    if not options:
        result = {
            "ok": False,
            "provider": "searchapi_google_hotels",
            "error_code": "no_hotel_results",
            "error": "Il provider non ha restituito hotel con prezzi analizzabili per i criteri richiesti.",
            "terminal_for_turn": True,
            "instruction": "Non riprovare con filtri diversi nello stesso turno; comunica l'assenza di risultati.",
            "destination": destination,
            "check_in_date": check_in,
            "check_out_date": check_out,
            "nights": nights,
            "adults": adults,
            "hotel_class": normalized_class,
            "quote_scope": quote_scope,
            "source_period": source_period,
            "options": [],
            "provider_results_count": len(data.get("properties") or []),
            "booking_status": "not_booked",
        }
        _searchapi.cache_put(_CACHE, cache_key, result)
        return result


    known_countries = [(opt.get("country") or "").upper() for opt in options if opt.get("country")]
    if expected_cc and known_countries and expected_cc not in known_countries:
        return {
            "ok": False,
            "location_fallback": True,
            "error": f"Il provider ha restituito hotel fuori da {destination} ({expected_cc}); risultati scartati.",
            "terminal_for_turn": True,
            "instruction": "Comunica che non ci sono risultati affidabili; non inventare hotel.",
            "destination": destination,
            "check_in_date": check_in,
            "check_out_date": check_out,
            "nights": nights,
            "adults": adults,
            "options": [],
            "booking_status": "not_booked",
        }

    best = min(options, key=lambda option: option["price_total_eur"])
    result: Dict[str, Any] = {
        "ok": True,
        "provider": "searchapi_google_hotels",
        "quote_scope": quote_scope,
        "source_period": source_period,
        "destination": destination,
        "check_in_date": check_in,
        "check_out_date": check_out,
        "duration_days": duration_days,
        "nights": nights,
        "adults": adults,
        "hotel_class": normalized_class,
        "currency": "EUR",
        "booking_status": "not_booked",
        "booking_note": "Opzioni informative: nessuna prenotazione è stata effettuata.",
        "best_hotel": best["name"],
        "best_price_per_night_eur": best["price_per_night_eur"],
        "best_price_total_eur": best["price_total_eur"],
        "options": options,
        "price_note": (
            "Prezzi dinamici per camera/soggiorno alle date indicate; disponibilità da riconfermare. "
            + (
                "Il provider li indica prima delle tasse, che possono aggiungersi al totale."
                if best.get("price_tax_status") == "before_taxes"
                else "Trattamento delle tasse come indicato dal provider."
            )
        ),
    }

    budget_per_person = trip.get("budget_per_person_eur")
    if isinstance(budget_per_person, (int, float)):
        total_budget = round(float(budget_per_person) * adults, 2)
        result["trip_budget_total_eur"] = total_budget
        result["remaining_trip_budget_after_hotel_eur"] = round(
            total_budget - best["price_total_eur"], 2
        )
        result["budget_note"] = (
            "Il residuo è calcolato sottraendo solo l'hotel: voli, pasti e attività non sono inclusi."
        )

    retrieved_at = datetime.now(timezone.utc)
    signature = hashlib.sha256(criteria_key.encode("utf-8")).hexdigest()[:16]
    result["search_signature"] = signature
    result["retrieved_at"] = retrieved_at.isoformat()
    result["quote_id"] = f"{signature}-{int(retrieved_at.timestamp())}"
    _searchapi.cache_put(_CACHE, cache_key, result, at=retrieved_at)
    _store_quote(tool_context, result)
    return _searchapi.slim_for_llm(result, "hotel")
