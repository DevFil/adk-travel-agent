"""Guardrail di esecuzione, persistenza e cronologia per il Travel Coordinator.

Modulo compatto per un'architettura ad agenti didattica (tirocinio triennale):
- persist_turn_constraints: salva vincoli espliciti e inietta la cronologia minima.
- guard_tool_routing: idrata i parametri dai vincoli salvati e previene loop.
- enforce_non_booking_language: garantisce il disclaimer 'selezionato, non prenotato'.
"""

import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from .state import extract_basic_trip_constraints, get_trip_state
from .tools.flights import search_flights
from .tools.hotels import search_hotels

# Vocabolario e indicatori per routing e selezioni (multilingua: IT / EN)
_FLIGHT_WORDS = {
    "volo", "voli", "volare", "aereo", "aerei", "flight", "flights", "fly",
    "partire", "partenza", "departure", "prezzo", "prezzi", "costo", "costi",
    "economico", "economici", "economica", "economiche", "tariffa", "tariffe",
}
_HOTEL_WORDS = {
    "hotel", "albergo", "alberghi", "alloggio", "alloggi", "pernottamento",
    "dormire", "camera", "camere", "booking", "stelle", "star", "stars",
    "accommodation", "stay", "room", "rooms",
}
_CHEAP_INDICATORS = (
    "più economic", "piu economic", "meno car", "costano meno", "costa meno",
    "cheapest", "cheaper", "lowest price", "prezzo più basso", "prezzo piu basso",
)
_ALT_DEST_INDICATORS = (
    "altra meta", "altre mete", "altra destinazione", "altre destinazioni",
    "cambiare meta", "different destination", "other destination", "alternative",
)
_ITINERARY_PHRASES = (
    "giorno per giorno", "day by day", "cosa fare", "cosa vedere",
    "what to do", "programma del viaggio", "programma di viaggio",
    "piano giornaliero", "piano di visita", "organizzami le giornate",
    "organizza le giornate", "schedule",
)
_ITINERARY_CHANGE_WORDS = {
    "modifica", "modificare", "cambia", "cambiare", "aggiungi", "aggiungere",
    "togli", "togliere", "sostituisci", "preferirei", "vorrei", "evita", "evitare",
    "change", "modify", "add", "remove", "replace", "prefer", "avoid",
}
_AFFIRMATIVE_WORDS = {
    "si", "sì", "ok", "va bene", "procedi", "certo", "volentieri",
    "perfetto", "vai", "fallo", "preparalo", "organizzalo", "yes", "sure", "proceed",
}
_SELECTION_VERBS = {
    "scelgo", "seleziono", "preferisco", "voglio", "desidero", "prendo",
    "confermo", "conferma", "va bene", "mi piace", "choose", "select", "prefer",
    "take", "confirm", "want", "like",
}
_ORDINALS = {
    "primo": 0, "prima": 0, "first": 0, "1": 0,
    "secondo": 1, "seconda": 1, "second": 1, "2": 1,
    "terzo": 2, "terza": 2, "third": 2, "3": 2,
}

_ONCE_PER_INVOCATION_TOOLS = {"search_flights", "search_hotels", "destination_advisor", "itinerary_planner"}
_SINGLE_EXTERNAL_CALL_TOOLS = {"search_flights", "search_hotels", "itinerary_planner"}
_PROTECTED_TRIP_UPDATE_FIELDS = {
    "start_date": "start_date",
    "duration_days": "duration_days",
    "budget_per_person_eur": "budget_per_person_eur",
    "travelers_count": "travelers_count",
    "hotel_class": "hotel_class",
}

_BOOKING_PHRASES = [
    (re.compile(r"\bvolo\s+confermato\b", re.I), "opzione di volo selezionata (non prenotata)"),
    (re.compile(r"\bhotel\s+confermato\b", re.I), "opzione hotel selezionata (non prenotata)"),
    (re.compile(r"\bprenotazione\s+confermata\b", re.I), "opzione selezionata; prenotazione non effettuata"),
    (re.compile(r"\b(?:ho|abbiamo)\s+prenotato\b", re.I), "ho selezionato nel piano, senza effettuare prenotazioni,"),
    (re.compile(r"\bconfermo\s+il\s+volo\b", re.I), "seleziono nel piano il volo (non prenotato)"),
]


# ==============================================================================
# 1. Idratazione e Gestione Dati Stato
# ==============================================================================

def _hydrate_specialist_args(tool_name: str, args: Dict[str, Any], trip: Dict[str, Any]) -> None:
    """Sovrascrive gli input LLM con i vincoli espliciti già certificati nello stato."""
    common_args = ("origins", "period", "duration_days", "budget_per_person_eur", "travelers_count", "interests")
    state_keys = ("origins", "start_date", "duration_days", "budget_per_person_eur", "travelers_count", "interests")

    if tool_name in ("destination_advisor", "itinerary_planner"):
        for arg, sk in zip(common_args, state_keys):
            val = trip.get(sk)
            if val is not None and val != [] and val != "":
                args[arg] = val
        if tool_name == "itinerary_planner" and trip.get("destination"):
            args["destination"] = trip["destination"]

    elif tool_name == "search_flights":
        if trip.get("origins"): args["origin_city"] = ", ".join(trip["origins"])
        if trip.get("destination"): args["destination_city"] = trip["destination"]
        if trip.get("start_date"): args["departure_date"] = trip["start_date"]
        if trip.get("duration_days"): args["duration_days"] = trip["duration_days"]
        if trip.get("travelers_count"): args["passengers"] = trip["travelers_count"]

    elif tool_name == "search_hotels":
        if trip.get("destination"): args["destination"] = trip["destination"]
        if trip.get("start_date"): args["check_in_date"] = trip["start_date"]
        if trip.get("duration_days"): args["duration_days"] = trip["duration_days"]
        if trip.get("travelers_count"): args["adults"] = trip["travelers_count"]
        if trip.get("hotel_class"): args["hotel_class"] = trip["hotel_class"]


def _latest_user_text(llm_request: LlmRequest) -> str:
    """Estrae l'ultimo testo umano dell'utente escludendo le function response tecniche."""
    for content in reversed(llm_request.contents or []):
        if content.role != "user":
            continue
        parts = content.parts or []
        if any(getattr(p, "function_response", None) or getattr(p, "function_call", None) for p in parts):
            continue
        text = " ".join(p.text or "" for p in parts).strip()
        if text:
            return text
    return ""


def _has_itinerary_intent(text: str, state: Any = None, logistics_already_selected: Optional[bool] = None) -> bool:
    """Riconosce la richiesta di itinerario tramite parole chiave, variazioni e conferme brevi."""
    lowered = text.casefold()
    clean_text = "".join(c if c.isalnum() or c.isspace() else " " for c in lowered).strip()
    tokens = clean_text.split()

    if any(t.startswith("itinerar") for t in tokens) or any(p in lowered for p in _ITINERARY_PHRASES):
        return True

    if state is not None and state.get("itinerary_plan"):
        if any(t in _ITINERARY_CHANGE_WORDS for t in tokens):
            return True

    if state is not None and not state.get("itinerary_plan"):
        ready = (
            logistics_already_selected
            if logistics_already_selected is not None
            else bool(state.get("report_ready") or (state.get("selected_flight_option") and state.get("selected_hotel_option")))
        )
        if ready:
            is_affirmative = any(t in _AFFIRMATIVE_WORDS for t in tokens) or clean_text in _AFFIRMATIVE_WORDS
            is_both_selection = any(p in lowered for p in _CHEAP_INDICATORS) or "entramb" in lowered or "both" in lowered
            if is_affirmative and not is_both_selection:
                return True

    return any(7 <= len(t) <= 13 and SequenceMatcher(None, t, "itinerario").ratio() >= 0.80 for t in tokens)


def _restore_logistics_selection_for_existing_itinerary(state: Any) -> None:
    """Sincronizza le selezioni logistiche se l'itinerario è già stato elaborato."""
    if not state.get("itinerary_plan"):
        return
    if not state.get("selected_flight_option"):
        sel = _selected_quote_option("", state.get("last_flight_quote"), "flight")
        if sel: state["selected_flight_option"] = sel
    if not state.get("selected_hotel_option"):
        sel = _selected_quote_option("", state.get("last_hotel_quote"), "hotel")
        if sel: state["selected_hotel_option"] = sel
    state["report_ready"] = bool(state.get("selected_flight_option") and state.get("selected_hotel_option"))


def _selected_quote_option(text: str, quote: Any, kind: str) -> Optional[Dict[str, Any]]:
    """Ricava una preferenza logistica da una quotazione già mostrata (per ordinale, nome o prezzo)."""
    if not isinstance(quote, dict):
        return None
    options = [opt for opt in quote.get("options") or [] if isinstance(opt, dict)]
    lowered = text.casefold()
    tokens = lowered.split()

    selected = None
    for token in tokens:
        clean_token = token.strip(".,;:!?()")
        if clean_token in _ORDINALS:
            idx = _ORDINALS[clean_token]
            if idx < len(options):
                selected = options[idx]
                break

    label_key = "airline" if kind == "flight" else "name"
    if selected is None:
        selected = next((opt for opt in options if str(opt.get(label_key) or "").strip().casefold() in lowered), None)

    if selected is None and any(ind in lowered for ind in _CHEAP_INDICATORS):
        priced = [opt for opt in options if isinstance(opt.get("price_total_eur"), (int, float))]
        if priced:
            selected = min(priced, key=lambda opt: opt["price_total_eur"])

    if selected is None and options:
        selected = options[0]

    fallback = (
        {
            "airline": quote.get("best_airline"),
            "departure_airport": quote.get("best_departure_airport"),
            "departure_airport_name": quote.get("best_departure_airport_name"),
            "price_per_person_eur": quote.get("best_price_per_person_eur"),
            "price_total_eur": quote.get("best_price_total_eur"),
        }
        if kind == "flight"
        else {
            "name": quote.get("best_hotel"),
            "price_per_night_eur": quote.get("best_price_per_night_eur"),
            "price_total_eur": quote.get("best_price_total_eur"),
        }
    )
    option = {k: v for k, v in dict(selected or fallback).items() if v is not None}
    return {"selection_status": "selected_not_booked", "quote_id": quote.get("quote_id"), "selected_option": option} if option else None


def _persist_explicit_logistics_selection(text: str, state: Dict[str, Any]) -> None:
    """Persiste le scelte logistiche (volo/hotel); una selezione non è mai una prenotazione."""
    flight_options = (state.get("last_flight_quote") or {}).get("options") or []
    hotel_options = (state.get("last_hotel_quote") or {}).get("options") or []
    lowered = text.casefold()
    clean_text = "".join(c if c.isalnum() or c.isspace() else " " for c in lowered)
    tokens = set(clean_text.split())

    has_flight_word = bool(tokens & {"volo", "voli", "aereo", "aerei", "flight", "flights"})
    has_flight_name = any(str(o.get("airline") or "").strip().casefold() in lowered for o in flight_options if o.get("airline"))
    select_flight = has_flight_word or has_flight_name

    has_hotel_word = bool(tokens & {"hotel", "albergo", "alberghi", "alloggio", "alloggi", "struttura", "camera", "camere", "room", "rooms", "stay"})
    has_hotel_name = any(str(o.get("name") or "").strip().casefold() in lowered for o in hotel_options if o.get("name"))
    select_hotel = has_hotel_word or has_hotel_name

    if "hotel_class" in (state.get("_turn_explicit_constraints") or {}):
        select_hotel = False

    has_selection_verb = bool(tokens & _SELECTION_VERBS) or "va bene" in lowered or "mi piace" in lowered
    has_cheap = any(ind in lowered for ind in _CHEAP_INDICATORS)
    has_ordinal = any(w in tokens for w in _ORDINALS)
    has_both = bool(
        "entramb" in lowered or "both" in lowered or "tutti e due" in lowered or "tutte e due" in lowered
        or ("confermo" in lowered and ("quest" in lowered or "opzioni" in lowered))
    )

    has_contextual_both = bool(
        state.get("last_flight_quote") and state.get("last_hotel_quote") and (
            has_cheap or has_both or (
                has_selection_verb and any(w in tokens for w in ("questi", "queste", "questo", "questa", "these", "both", "all"))
            ) or (
                any(w in tokens for w in ("si", "sì", "yes", "ok")) and any(w in lowered for w in ("conferm", "proced", "bene"))
            )
        )
    )

    if not (has_selection_verb or has_contextual_both or ((select_flight or select_hotel) and (has_ordinal or has_cheap))):
        return

    if any(neg in lowered for neg in ("anzi no", "non voglio", "cambia", "cerca altr", "different", "not this")):
        return

    if has_both or (not select_flight and not select_hotel and has_contextual_both):
        select_flight = select_hotel = True

    if select_flight:
        sel = _selected_quote_option(text, state.get("last_flight_quote"), "flight")
        if sel: state["selected_flight_option"] = sel
    if select_hotel:
        sel = _selected_quote_option(text, state.get("last_hotel_quote"), "hotel")
        if sel: state["selected_hotel_option"] = sel

    state["report_ready"] = bool(state.get("selected_flight_option") and state.get("selected_hotel_option"))


def _guard_trip_update_args(args: Dict[str, Any], trip: Dict[str, Any], explicit_constraints: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Impedisce che numeri o dettagli presenti negli output dei tool inquinino lo stato."""
    for arg_name, state_name in _PROTECTED_TRIP_UPDATE_FIELDS.items():
        if state_name in explicit_constraints:
            args[arg_name] = explicit_constraints[state_name]
        elif trip.get(state_name) is not None and arg_name in args:
            args[arg_name] = trip[state_name]

    changes = {k: v for k, v in args.items() if v is not None and k in trip and v != trip.get(k)}
    if changes:
        return None
    return {
        "ok": True,
        "updated": {},
        "no_change": True,
        "instruction": "Nessun vincolo esplicito dell'utente è cambiato. Non dichiarare correzioni o aggiornamenti dello stato.",
    }


# ==============================================================================
# 2. Cronologia Minima del Dialogo (Token-Efficient Context)
# ==============================================================================

def extract_minimal_dialogue(
    callback_context: CallbackContext,
    current_invocation_id: Optional[str] = None,
    max_turns: int = 4,
) -> List[types.Content]:
    """Recupera gli ultimi 2-4 scambi testuali puliti (user <-> model), escludendo i payload dei tool."""
    turns: List[types.Content] = []
    session = getattr(callback_context, "session", None)
    if session and getattr(session, "events", None):
        for ev in reversed(session.events):
            if current_invocation_id and getattr(ev, "invocation_id", None) == current_invocation_id:
                continue
            if not ev.content or not ev.content.parts or ev.get_function_calls() or ev.get_function_responses():
                continue
            full_text = " ".join(p.text for p in ev.content.parts if getattr(p, "text", None)).strip()
            if full_text:
                role = ev.content.role or ("user" if ev.author == "user" else "model")
                turns.append(types.Content(role=role, parts=[types.Part(text=full_text[:1200])]))
                if len(turns) >= max_turns:
                    break
        turns.reverse()

    state = getattr(callback_context, "state", None) or {}
    if not turns and state.get("_dialogue_history"):
        for entry in state["_dialogue_history"][-max_turns:]:
            text = (entry.get("text") or "").strip()
            if text:
                turns.append(types.Content(role=entry.get("role", "user"), parts=[types.Part(text=text[:1200])]))

    while turns and turns[0].role != "user":
        turns.pop(0)
    if not turns:
        return []

    normalized: List[types.Content] = []
    for item in turns:
        if not normalized or normalized[-1].role != item.role:
            normalized.append(item)
        else:
            t1, t2 = normalized[-1].parts[0].text or "", item.parts[0].text or ""
            normalized[-1] = types.Content(role=item.role, parts=[types.Part(text=f"{t1}\n{t2}"[:1500])])
    return normalized


def inject_minimal_dialogue_history(llm_request: LlmRequest, history_turns: List[types.Content]) -> None:
    """Inietta i turni conversazionali in llm_request.contents mantenendo l'alternanza corretta dei ruoli."""
    if not history_turns:
        return
    if not llm_request.contents:
        llm_request.contents = list(history_turns)
        return

    first_curr = llm_request.contents[0].parts[0].text if llm_request.contents[0].parts and getattr(llm_request.contents[0].parts[0], "text", None) else None
    first_hist = history_turns[0].parts[0].text if history_turns[0].parts and getattr(history_turns[0].parts[0], "text", None) else None
    if first_curr and first_hist and first_curr == first_hist:
        return

    hist_copy = [types.Content(role=c.role, parts=[types.Part(text=p.text) for p in (c.parts or []) if getattr(p, "text", None)]) for c in history_turns]
    target_role = "model" if (llm_request.contents[0].role or "user") == "user" else "user"
    while hist_copy and hist_copy[-1].role != target_role:
        hist_copy.pop(-1)

    if hist_copy:
        llm_request.contents = hist_copy + list(llm_request.contents)


# ==============================================================================
# 3. Callbacks Principali ADK (before_model, after_model, before_tool)
# ==============================================================================

def persist_turn_constraints(callback_context: CallbackContext, llm_request: LlmRequest) -> Optional[LlmResponse]:
    """Callback pre-modello: memorizza vincoli espliciti e inietta la cronologia minima nel turno."""
    inv_id = getattr(callback_context, "invocation_id", None)
    history_turns = extract_minimal_dialogue(callback_context, current_invocation_id=inv_id)
    inject_minimal_dialogue_history(llm_request, history_turns)

    if inv_id and callback_context.state.get("_constraints_invocation_id") == inv_id:
        return None
    if inv_id:
        callback_context.state["_constraints_invocation_id"] = inv_id

    text = _latest_user_text(llm_request)
    if not text:
        callback_context.state["_turn_explicit_constraints"] = {}
        return None

    if hasattr(callback_context, "state") and callback_context.state is not None:
        hist = list(callback_context.state.get("_dialogue_history") or [])
        if not hist or hist[-1].get("text") != text:
            hist.append({"role": "user", "text": text[:1200]})
            callback_context.state["_dialogue_history"] = hist[-6:]

    logistics_ready = bool(
        callback_context.state.get("report_ready")
        or (callback_context.state.get("selected_flight_option") and callback_context.state.get("selected_hotel_option"))
    )
    updates = extract_basic_trip_constraints(text, callback_context.state)
    _restore_logistics_selection_for_existing_itinerary(callback_context.state)
    _persist_explicit_logistics_selection(text, callback_context.state)
    callback_context.state["_turn_explicit_constraints"] = dict(updates)

    itinerary_requested = _has_itinerary_intent(text, callback_context.state, logistics_already_selected=logistics_ready)
    clean_tokens = set("".join(c if c.isalnum() or c.isspace() else " " for c in text.casefold()).split())
    callback_context.state["_routing_intent"] = {
        "flight_search": bool(clean_tokens & _FLIGHT_WORDS or any(w in text.casefold() for w in ("volo", "voli", "flight", "aereo"))),
        "hotel_search": bool(clean_tokens & _HOTEL_WORDS or any(w in text.casefold() for w in ("hotel", "alberg", "room", "stay"))),
        "cheapest_dates": any(ind in text.casefold() for ind in _CHEAP_INDICATORS),
        "alternative_destinations": any(ind in text.casefold() for ind in _ALT_DEST_INDICATORS),
        "itinerary_request": itinerary_requested,
    }

    if updates:
        rendered = ", ".join(f"{k}={v}" for k, v in updates.items())
        llm_request.append_instructions([f"VINCOLI GIÀ SALVATI AUTOMATICAMENTE: {rendered}. Non richiederli di nuovo."])
    if itinerary_requested:
        llm_request.append_instructions(["L'utente richiede o conferma l'itinerario: esegui `itinerary_planner` una sola volta prima di presentare il report finale."])

    return None


def enforce_non_booking_language(callback_context: CallbackContext, llm_response: LlmResponse) -> Optional[LlmResponse]:
    """Callback post-modello: garantisce che nessuna formula affermi prenotazioni effettuate."""
    content = llm_response.content
    if not content or llm_response.partial or any(p.function_call or p.function_response for p in (content.parts or [])):
        return None

    changed = False
    normalized_parts = []
    for part in content.parts or []:
        original = part.text or ""
        text = original
        for pattern, replacement in _BOOKING_PHRASES:
            text = pattern.sub(replacement, text)
        changed = changed or (text != original)
        normalized_parts.append(types.Part(text=text))

    final_content = types.Content(role=content.role or "model", parts=normalized_parts) if changed else content
    final_text = " ".join(p.text or "" for p in (final_content.parts or []) if getattr(p, "text", None)).strip()

    if final_text and hasattr(callback_context, "state") and callback_context.state is not None:
        hist = list(callback_context.state.get("_dialogue_history") or [])
        if not hist or hist[-1].get("text") != final_text:
            hist.append({"role": "model", "text": final_text[:1200]})
            callback_context.state["_dialogue_history"] = hist[-6:]

    if not changed:
        return None
    return llm_response.model_copy(update={"content": final_content}, deep=True)


def _search_from_state(tool_name: str, tool_context: ToolContext) -> Dict[str, Any]:
    """Helper unificato per ricerche automatiche di voli o hotel derivate dallo stato."""
    trip = get_trip_state(tool_context)
    missing = [
        label
        for field, label in [
            ("origins" if tool_name == "search_flights" else None, "città di partenza"),
            ("destination", "destinazione"),
            ("start_date", "periodo"),
            ("duration_days", "durata"),
        ]
        if field and not trip.get(field)
    ]
    if missing:
        item = "i voli" if tool_name == "search_flights" else "gli hotel"
        return {"ok": False, "routing_guard": True, "error": f"Dati mancanti per cercare {item}: " + ", ".join(missing)}

    if tool_name == "search_flights":
        res = search_flights(
            origin_city=", ".join(trip["origins"]),
            destination_city=trip["destination"],
            departure_date=trip.get("start_date"),
            passengers=trip.get("travelers_count") or 1,
            duration_days=trip.get("duration_days"),
            tool_context=tool_context,
        )
        intent = tool_context.state.get("_routing_intent") or {}
        if intent.get("cheapest_dates"):
            res["cheapest_dates_requested"] = True
            res["cheapest_dates_status"] = (
                "provider_alternatives_available" if res.get("cheaper_alternatives") else "no_cheaper_alternatives_returned"
            )
    else:
        res = search_hotels(
            destination=trip["destination"],
            check_in_date=trip.get("start_date"),
            duration_days=trip.get("duration_days"),
            adults=trip.get("travelers_count") or 1,
            hotel_class=trip.get("hotel_class"),
            tool_context=tool_context,
        )

    res["routing_guard"] = True
    res["rerouted_to"] = tool_name
    return res


def _flight_search_from_state(tool_context: ToolContext) -> Dict[str, Any]:
    return _search_from_state("search_flights", tool_context)


def _hotel_search_from_state(tool_context: ToolContext) -> Dict[str, Any]:
    return _search_from_state("search_hotels", tool_context)


def guard_tool_routing(tool: BaseTool, args: Dict[str, Any], tool_context: ToolContext) -> Optional[Dict[str, Any]]:
    """Guardrail pre-tool: idratazione argomenti, anti-loop e verifiche routing."""
    trip = get_trip_state(tool_context)
    _hydrate_specialist_args(tool.name, args, trip)

    if tool.name == "update_trip_details":
        guarded = _guard_trip_update_args(args, trip, tool_context.state.get("_turn_explicit_constraints") or {})
        if guarded is not None:
            return guarded

    inv_id = getattr(tool_context, "invocation_id", None) or "unknown"
    if tool_context.state.get("_tool_guard_invocation_id") != inv_id:
        tool_context.state["_tool_guard_invocation_id"] = inv_id
        tool_context.state["_tool_calls_this_invocation"] = []
        tool_context.state["_external_tools_this_invocation"] = []

    # Protezione anti-duplicati provider esterni nel turno
    if tool.name in _SINGLE_EXTERNAL_CALL_TOOLS:
        used = tool_context.state.get("_external_tools_this_invocation") or []
        if tool.name in used:
            msg = (
                "L'itinerario è già stato elaborato in questo turno: presenta il piano ottenuto senza richiamare il planner."
                if tool.name == "itinerary_planner"
                else "Questo provider è già stato interrogato nel turno. Non cambiare filtri e non riprovare."
            )
            return {
                "ok": False,
                "retry_blocked": True,
                "terminal_for_turn": True,
                "blocked_tool": tool.name,
                "instruction": msg,
            }
        tool_context.state["_external_tools_this_invocation"] = [*used, tool.name]

    # Protezione anti-loop chiamate identiche
    if tool.name in _ONCE_PER_INVOCATION_TOOLS:
        sig = json.dumps({"tool": tool.name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)
        calls = tool_context.state.get("_tool_calls_this_invocation") or []
        if sig in calls:
            return {
                "ok": False,
                "retry_blocked": True,
                "terminal_for_turn": True,
                "blocked_tool": tool.name,
                "instruction": "Chiamata identica già eseguita in questo turno. Non riprovare.",
            }
        tool_context.state["_tool_calls_this_invocation"] = [*calls, sig]

    intent = tool_context.state.get("_routing_intent") or {}

    if tool.name == "itinerary_planner" and not intent.get("itinerary_request"):
        return {
            "ok": False,
            "routing_guard": True,
            "terminal_for_turn": True,
            "blocked_tool": "itinerary_planner",
            "instruction": "L'utente non ha richiesto un itinerario. Prima presenta voli e hotel per la destinazione scelta.",
        }

    if tool.name == "destination_advisor" and trip.get("destination"):
        if intent.get("alternative_destinations"):
            return None
        if intent.get("hotel_search"):
            return _hotel_search_from_state(tool_context)
        if intent.get("flight_search"):
            return _flight_search_from_state(tool_context)
        return {
            "ok": False,
            "routing_guard": True,
            "blocked_tool": "destination_advisor",
            "confirmed_destination": trip["destination"],
            "instruction": "La meta è già confermata: non proporre altre destinazioni.",
        }

    return None
