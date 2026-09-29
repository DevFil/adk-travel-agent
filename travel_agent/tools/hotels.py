"""Ricerca hotel in tempo reale tramite Google Hotels su SearchApi.io."""

import hashlib
import os
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv
from google.adk.tools import ToolContext

from .flights import _format_date_with_source, _provider_error_code, _provider_http_error


load_dotenv()

# Chiave volutamente distinta da SEARCHAPI_KEY, riservata ai voli.
SEARCHAPI_HOTELS_KEY = os.getenv("SEARCHAPI_HOTELS_KEY", "")
SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"

_CACHE_TTL_SECONDS = 15 * 60
_CACHE: Dict[str, tuple[datetime, Dict[str, Any]]] = {}
_PARSER_VERSION = "v2-before-taxes"


def _number(price: Any) -> Optional[float]:
    """Estrae un importo dai formati prezzo documentati e realmente osservati."""
    if isinstance(price, (int, float)):
        return round(float(price), 2)
    if not isinstance(price, dict):
        return None
    # SearchApi può restituire il totale standard oppure soltanto l'importo
    # prima delle tasse. Il payload reale del 26/09/2026 usa quest'ultimo.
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
    """Cerca fino a tre hotel. Usa date YYYY-MM-DD; hotel_class accetta 2-5 separati da virgola."""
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
        return {"ok": False, "error": "Data o periodo di check-in mancante."}

    check_in, date_source = _format_date_with_source(source_period)
    check_in_value = date.fromisoformat(check_in)

    if adults is None:
        adults = trip.get("travelers_count") or 1
    adults = int(adults)
    if not 1 <= adults <= 10:
        return {"ok": False, "error": "Il numero di adulti deve essere compreso tra 1 e 10."}

    if check_out_date:
        check_out, _ = _format_date_with_source(check_out_date)
        check_out_value = date.fromisoformat(check_out)
        if check_out_value <= check_in_value:
            return {"ok": False, "error": "Il check-out deve essere successivo al check-in."}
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

    quote_scope = {
        "explicit_date": "exact_or_derived_window",
        "representative_month_date": "representative_period",
        "default_date": "default_window",
    }[date_source]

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
    cached = _CACHE.get(cache_key)
    if cached:
        cached_at, cached_result = cached
        if (datetime.now(timezone.utc) - cached_at).total_seconds() <= _CACHE_TTL_SECONDS:
            result = deepcopy(cached_result)
            _store_quote(tool_context, result)
            return result
        _CACHE.pop(cache_key, None)

    if not SEARCHAPI_HOTELS_KEY:
        return {
            "ok": False,
            "error": "SEARCHAPI_HOTELS_KEY non configurata.",
            "error_code": "provider_not_configured",
            "terminal_for_turn": True,
            "instruction": "Configura la chiave hotel; non riprovare e non inventare prezzi.",
        }

    params: Dict[str, Any] = {
        "engine": "google_hotels",
        "q": destination,
        "check_in_date": check_in,
        "check_out_date": check_out,
        "currency": "EUR",
        "hl": "it",
        "gl": "it",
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

    data: Optional[Dict[str, Any]] = None
    last_error = None
    last_status_code: Optional[int] = None
    for _ in range(2):
        try:
            response = httpx.get(SEARCHAPI_URL, params=params, timeout=15.0)
            last_status_code = response.status_code
            if response.status_code == 200:
                candidate = response.json()
                if not isinstance(candidate, dict):
                    last_error = "Risposta SearchApi Hotels non valida (formato inatteso)"
                    continue
                if candidate.get("error"):
                    last_error = str(candidate["error"])
                    break
                else:
                    data = candidate
                    break
            else:
                last_error = _provider_http_error(response)
                if 400 <= response.status_code < 500:
                    break
        except Exception as exc:
            last_error = f"Errore di rete ({exc.__class__.__name__}): {exc}"

    if data is None:
        terminal = last_status_code is not None and 400 <= last_status_code < 500
        return {
            "ok": False,
            "error": last_error or "Impossibile recuperare gli hotel da SearchApi.",
            "error_code": _provider_error_code(last_status_code),
            "terminal_for_turn": terminal,
            "instruction": (
                "Non riprovare in questo turno. Riporta esattamente l'errore del provider; "
                "non definirlo temporaneo e non inventare prezzi."
                if terminal
                else "Segnala l'errore senza inventare prezzi."
            ),
        }

    search_information = data.get("search_information") or {}
    if search_information.get("is_location_fallback"):
        return {
            "ok": False,
            "location_fallback": True,
            "error": "Il provider ha restituito strutture fuori dalla destinazione richiesta; risultati scartati.",
        }

    options = []
    for item in data.get("properties") or []:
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
                "link": (offer.get("link") if offer else None) or item.get("link"),
                "property_token": item.get("property_token"),
            }
        )
        if len(options) >= 3:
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
        _CACHE[cache_key] = (datetime.now(timezone.utc), deepcopy(result))
        return result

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
    _CACHE[cache_key] = (retrieved_at, deepcopy(result))
    _store_quote(tool_context, result)
    return result
