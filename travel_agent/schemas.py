"""Schemi di input e di output degli agenti specialistici."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DestinationAdvisorInput(BaseModel):
    origins: List[str] = Field(default_factory=list)
    period: str = Field(description="Data di partenza YYYY-MM-DD")
    duration_days: int
    budget_per_person_eur: Optional[float] = None
    travelers_count: int = 1
    interests: List[str] = Field(default_factory=list)
    user_request: Optional[str] = Field(
        default=None, description="Vincoli dell'utente sulla meta (area, clima, tipo)"
    )


class DestinationOption(BaseModel):
    city: str
    country: str
    iata: Optional[str] = None
    why: str
    climate: str
    flight: str
    flight_quote: Optional[Dict[str, Any]] = None
    budget_fit: str


class DestinationAdvice(BaseModel):
    options: List[DestinationOption] = Field(min_length=2, max_length=3)
    recommended_city: str
    recommendation_reason: str
    selection_basis: Literal["climate_only", "climate_and_flight_price"] = "climate_only"
    search_criteria: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class ItineraryPlannerInput(BaseModel):
    destination: str
    period: Optional[str] = Field(default=None, description="Data di partenza YYYY-MM-DD")
    duration_days: int
    interests: List[str] = Field(default_factory=list)
    budget_per_person_eur: Optional[float] = None
    travelers_count: int = 1
    requested_changes: Optional[str] = None


class ItineraryDay(BaseModel):
    day: int
    label: str
    morning: str
    afternoon: str
    evening: str
    practical_note: Optional[str] = None


class ItineraryPlan(BaseModel):
    destination: str
    days: List[ItineraryDay]
    activity_cost_eur_per_person: Optional[float] = None
    meals_eur_per_person_per_day: Optional[float] = None
    notes: List[str] = Field(default_factory=list)

