"""Tool di calcolo matematico deterministico del budget per il viaggio."""

from typing import Any, Dict, Optional


def calculate_trip_budget(
    budget_max_eur: float,
    duration_days: int,
    travelers_count: int = 1,
    transport_cost_per_person_eur: float = 0.0,
    hotel_per_night_eur: float = 0.0,
    daily_food_per_person_eur: float = 35.0,
    activities_cost_eur: float = 0.0,
) -> Dict[str, Any]:
    """Esegue il calcolo deterministico dei costi stimati del viaggio e verifica il budget.

    Usa questo tool per verificare la sostenibilità economica del piano, per calcolare
    quanto rimane a disposizione al giorno per extra, o per rilevare eventuali sforamenti.

    Args:
        budget_max_eur: Tetto massimo di budget complessivo dichiarato dall'utente in Euro.
        duration_days: Durata totale del viaggio in giorni.
        travelers_count: Numero totale di persone che viaggiano (default 1).
        transport_cost_per_person_eur: Costo stimato del trasporto (volo/treno A/R) per singola persona.
        hotel_per_night_eur: Costo stimato a notte per la sistemazione/camera in hotel/Airbnb.
        daily_food_per_person_eur: Spesa media giornaliera per persona per cibo e bevande (default 35€).
        activities_cost_eur: Totale stimato per biglietti di musei, attrazioni e tour.
    """
    travelers = max(1, travelers_count)
    days = max(1, duration_days)
    nights = max(1, days - 1)

    # Calcolo voci di spesa
    total_transport = round(transport_cost_per_person_eur * travelers, 2)
    total_hotel = round(hotel_per_night_eur * nights, 2)
    total_food = round(daily_food_per_person_eur * days * travelers, 2)
    total_activities = round(activities_cost_eur, 2)

    total_estimated = round(total_transport + total_hotel + total_food + total_activities, 2)
    cost_per_person = round(total_estimated / travelers, 2)
    balance = round(budget_max_eur - total_estimated, 2)
    is_within_budget = balance >= 0

    if balance > 50:
        status = "UNDER_BUDGET"
        suggestion = f"Ottimo margine: avanzano {balance:.2f} € (circa {round(balance / days, 2)} € extra al giorno) per shopping o cene speciali."
    elif balance >= 0:
        status = "BALANCED"
        suggestion = f"Budget perfettamente bilanciato: margine residuo di {balance:.2f} €."
    else:
        status = "OVER_BUDGET"
        deficit = abs(balance)
        max_hotel_rec = max(20.0, hotel_per_night_eur - (deficit / nights))
        suggestion = (
            f"Attenzione: superamento del budget di {deficit:.2f} €. "
            f"Per rientrare nei costi, si consiglia di scegliere un alloggio fino a {max_hotel_rec:.0f} €/notte "
            f"oppure ridurre la diaria pasti a circa {max(20.0, daily_food_per_person_eur - (deficit / (days * travelers))):.0f} €/persona."
        )

    return {
        "ok": True,
        "budget_max_eur": budget_max_eur,
        "total_estimated_eur": total_estimated,
        "cost_per_person_eur": cost_per_person,
        "balance_eur": balance,
        "is_within_budget": is_within_budget,
        "status": status,
        "breakdown": {
            "transport_total_eur": total_transport,
            "hotel_total_eur": total_hotel,
            "hotel_nights": nights,
            "food_total_eur": total_food,
            "activities_total_eur": total_activities,
        },
        "suggestion": suggestion,
        "summary": (
            f"Spesa stimata totale: {total_estimated:.2f} € su un budget di {budget_max_eur:.2f} €. "
            f"Stato: {'in linea col budget' if is_within_budget else 'sfora il budget'}. {suggestion}"
        ),
    }
