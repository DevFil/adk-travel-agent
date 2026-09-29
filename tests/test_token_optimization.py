import os
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ["PHOENIX_ENABLE"] = "false"

from travel_agent.agent import get_coordinator_instruction, root_agent
from travel_agent.callbacks import (
    enforce_non_booking_language,
    guard_tool_routing,
    persist_turn_constraints,
)
from travel_agent.schemas import DestinationAdvice, ItineraryPlan, make_json_output_normalizer
from travel_agent.state import (
    compact_state_for_prompt,
    extract_basic_trip_constraints,
    get_trip_state,
    update_trip_details,
)
from travel_agent.tools.budget import calculate_trip_budget
from travel_agent.tools.destinations import research_destinations
from travel_agent.tools import flights as flight_tools
from travel_agent.tools import hotels as hotel_tools
from travel_agent.tools import places as place_tools
from travel_agent.tools.flights import get_nearby_airports, search_best_flight, search_flights
from travel_agent.tools.hotels import search_hotels
from travel_agent.tools.itinerary import build_itinerary


class FakeToolContext:
    def __init__(self, state=None, invocation_id="test-invocation"):
        self.state = state or {}
        self.actions = SimpleNamespace(skip_summarization=False)
        self.invocation_id = invocation_id


class FakeAdkState:
    """Subset dell'interfaccia ADK State: volutamente privo di pop e del."""

    def __init__(self, values=None):
        self._values = dict(values or {})

    def get(self, key, default=None):
        return self._values.get(key, default)

    def __getitem__(self, key):
        return self._values[key]

    def __setitem__(self, key, value):
        self._values[key] = value


class StateTests(unittest.TestCase):
    def test_multiple_origins_are_persisted_from_the_user_message(self):
        state = {}

        updates = extract_basic_trip_constraints(
            "Weekend di 3 giorni a novembre con partenza da Bologna o Milano. Cerco il sole.",
            state,
        )

        self.assertEqual(updates["origins"], ["Bologna", "Milano"])
        self.assertEqual(state["trip"]["origins"], ["Bologna", "Milano"])

    def test_basic_constraints_are_persisted_without_a_model_tool_call(self):
        state = {}

        updates = extract_basic_trip_constraints(
            "Viaggio di 5 giorni a inizio dicembre, saremo in 2, budget 500 euro a persona",
            state,
        )

        self.assertEqual(updates["duration_days"], 5)
        self.assertEqual(updates["start_date"], "inizio dicembre")
        self.assertEqual(updates["travelers_count"], 2)
        self.assertEqual(updates["budget_per_person_eur"], 500)
        self.assertEqual(state["trip"]["duration_days"], 5)

    def test_old_state_is_migrated_without_placeholder_destination(self):
        context = FakeToolContext(
            {
                "trip": {
                    "origin": "Milano",
                    "destination": "Da definire (Europa)",
                    "budget_eur": 350,
                    "interests": ["sole"],
                }
            }
        )

        trip = get_trip_state(context)

        self.assertEqual(trip["origins"], ["Milano"])
        self.assertIsNone(trip["destination"])
        self.assertEqual(trip["budget_per_person_eur"], 350)
        self.assertNotIn("origin", trip)
        self.assertNotIn("budget_eur", trip)

    def test_update_returns_only_delta_and_missing_fields(self):
        context = FakeToolContext()

        result = update_trip_details(
            origins=["Bologna", "Milano", "Bologna"],
            start_date="novembre 2026",
            duration_days=3,
            budget_per_person_eur=350,
            interests=["sole", "relax"],
            tool_context=context,
        )

        self.assertEqual(result["updated"]["origins"], ["Bologna", "Milano"])
        self.assertEqual(result["missing"], ["destinazione"])
        self.assertNotIn("saved_trip", result)

    def test_prompt_state_is_bounded(self):
        state = {
            "trip": {},
            "itinerary_plan": {"destination": "Roma", "days": ["x" * 1000] * 10},
        }

        snapshot = compact_state_for_prompt(state)

        self.assertLess(len(snapshot), 1000)
        self.assertIn("Piano completo omesso", snapshot)

    def test_hotel_class_is_extracted_from_user_text(self):
        cases = {
            "anzi no voglio l'hotel con un rapporto qualità/prezzo migliore, minimo 3 stelle": "3,4,5",
            "cerco una sistemazione almeno 4 stelle": "4,5",
            "vogliamo hotel 3 o 4 stelle": "3,4",
            "hotel a 4 stelle": "4",
            "3+ stelle per favore": "3,4,5",
            "min 4*": "4,5",
            "3*": "3",
            "qualsiasi hotel": None,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                state = {}
                updates = extract_basic_trip_constraints(text, state)
                self.assertEqual(state["trip"]["hotel_class"], expected)
                self.assertEqual(updates.get("hotel_class"), expected)


class ToolTests(unittest.TestCase):
    @patch.dict(os.environ, {"GEOAPIFY_API_KEY": "test-key"})
    @patch("travel_agent.tools.places._geocode_city")
    @patch("travel_agent.tools.places.httpx.get")
    def test_city_pois_are_balanced_and_restaurants_are_capped(self, http_get, geocode):
        geocode.return_value = {
            "latitude": 39.47,
            "longitude": -0.38,
            "name": "Valencia",
            "country": "Spagna",
        }
        features = [
            {
                "properties": {
                    "name": f"Ristorante {index}",
                    "categories": ["catering.restaurant"],
                    "quarter": "Centro",
                }
            }
            for index in range(1, 7)
        ] + [
            {
                "properties": {
                    "name": name,
                    "categories": ["tourism.sights"],
                    "quarter": "Centro",
                }
            }
            for name in ("Plaza Mayor", "Quartiere Storico", "Giardini del Turia")
        ]
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"features": features},
        )
        http_get.return_value = response

        result = place_tools.search_attractions(
            city="Valencia",
            categories=["città e quartieri", "street food"],
        )

        self.assertTrue(result["ok"])
        self.assertNotIn("catering.restaurant", place_tools.CATEGORY_MAPPINGS["citta"])
        result_categories = [item["category"] for item in result["attractions"]]
        self.assertEqual(result_categories[:3], ["monumenti_e_scorci"] * 3)
        self.assertEqual(result_categories.count("gastronomia"), 2)

    def setUp(self):
        flight_tools._CACHE.clear()
        flight_tools._ACCOUNT_USAGE_CACHE = None
        hotel_tools._CACHE.clear()

    def test_budget_is_consistently_per_person(self):
        result = calculate_trip_budget(
            budget_per_person_eur=350,
            duration_days=3,
            travelers_count=2,
            transport_cost_per_person_eur=100,
            hotel_per_night_eur=100,
            daily_food_per_person_eur=25,
            activities_per_person_eur=20,
        )

        self.assertEqual(result["budget_total_eur"], 700)
        self.assertEqual(result["total_estimated_eur"], 590)
        self.assertEqual(result["cost_per_person_eur"], 295)
        self.assertTrue(result["is_within_budget"])

    def test_new_quotes_invalidate_selections_without_dict_pop(self):
        flight_state = FakeAdkState(
            {
                "last_flight_quote": {"quote_id": "old-flight"},
                "selected_flight_option": {"selection_status": "selected_not_booked"},
                "report_ready": True,
            }
        )
        flight_context = SimpleNamespace(state=flight_state)
        flight_tools._store_quote(
            flight_context,
            {
                "ok": True,
                "quote_id": "new-flight",
                "best_price_per_person_eur": 50,
            },
        )

        self.assertIsNone(flight_state.get("selected_flight_option"))
        self.assertFalse(flight_state.get("report_ready"))
        self.assertEqual(flight_state.get("last_flight_quote")["quote_id"], "new-flight")

        hotel_state = FakeAdkState(
            {
                "last_hotel_quote": {"quote_id": "old-hotel"},
                "selected_hotel_option": {"selection_status": "selected_not_booked"},
                "report_ready": True,
            }
        )
        hotel_context = SimpleNamespace(state=hotel_state)
        hotel_tools._store_quote(
            hotel_context,
            {
                "ok": True,
                "quote_id": "new-hotel",
                "best_price_total_eur": 200,
            },
        )

        self.assertIsNone(hotel_state.get("selected_hotel_option"))
        self.assertFalse(hotel_state.get("report_ready"))
        self.assertEqual(hotel_state.get("last_hotel_quote")["quote_id"], "new-hotel")

    @patch("travel_agent.tools.destinations.search_best_flight")
    @patch("travel_agent.tools.destinations.get_climate_seasonality")
    @patch("travel_agent.tools.destinations.get_searchapi_account_usage")
    def test_destination_research_aggregates_once_per_city(self, usage, climate, flight):
        usage.return_value = {"ok": True, "remaining_credits": 100}
        climate.side_effect = lambda city, month: {"ok": True, "city": city, "month": month}
        flight.side_effect = lambda **kwargs: {
            "ok": True,
            "destination": kwargs["destination_city"],
        }

        context = FakeToolContext()
        result = research_destinations(
            cities=["Valencia", "Malaga", "Lisbona", "Atene"],
            origins=["Bologna", "Milano"],
            period="novembre 2026",
            duration_days=3,
            budget_per_person_eur=350,
            tool_context=context,
        )

        self.assertEqual(len(result["options"]), 3)
        self.assertEqual(climate.call_count, 3)
        self.assertEqual(flight.call_count, 3)
        self.assertTrue(all(call.kwargs["duration_days"] == 3 for call in flight.call_args_list))
        self.assertTrue(all(call.kwargs["month"] == 11 for call in climate.call_args_list))
        self.assertEqual(result["recommended_city"], "Valencia")
        DestinationAdvice.model_validate(result)
        self.assertEqual(context.state["destination_advice"], result)
        self.assertTrue(context.actions.skip_summarization)

    @patch("travel_agent.tools.flights.search_flights")
    def test_advisor_flight_result_omits_verbose_options(self, mocked_search):
        mocked_search.return_value = {
            "ok": True,
            "origin": "BLQ",
            "destination": "VLC",
            "departure_date": "2026-11-10",
            "return_date": "2026-11-13",
            "best_price_per_person_eur": 42,
            "best_price_total_eur": 42,
            "best_airline": "Example Air",
            "best_departure_airport": "BLQ",
            "price_evaluation": "conveniente",
            "options": [{"large": "payload"}],
            "message": "duplicato",
        }

        result = search_best_flight("Bologna", "Valencia")

        self.assertNotIn("options", result)
        self.assertNotIn("message", result)
        self.assertEqual(result["best_price_per_person_eur"], 42)

    def test_nearby_airports_preserve_every_explicit_origin(self):
        expanded = get_nearby_airports("BLQ,MXP", max_count=10).split(",")

        self.assertIn("BLQ", expanded)
        self.assertIn("MXP", expanded)

    @patch("travel_agent.tools.flights.httpx.get")
    @patch("travel_agent.tools.flights._to_iata")
    def test_flight_search_uses_period_and_duration_from_state(self, to_iata, http_get):
        to_iata.side_effect = ["BLQ,MXP", "AGP"]
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "best_flights": [
                    {
                        "price": 39,
                        "total_duration": 150,
                        "flights": [
                            {
                                "airline": "Example Air",
                                "departure_airport": {
                                    "id": "MXP",
                                    "name": "Milano Malpensa",
                                    "time": "08:00",
                                },
                                "arrival_airport": {"id": "AGP", "time": "10:30"},
                            }
                        ],
                    }
                ]
            },
        )
        context = FakeToolContext(
            {"trip": {"start_date": "novembre 2030", "duration_days": 3}}
        )

        with patch.object(flight_tools, "SEARCHAPI_KEY", "test-key"):
            result = search_flights(
                origin_city="Bologna, Milano",
                destination_city="Málaga",
                departure_date=None,
                return_date=None,
                tool_context=context,
            )

        self.assertEqual(result["departure_date"], "2030-11-15")
        self.assertEqual(result["return_date"], "2030-11-17")
        self.assertEqual(result["duration_days"], 3)
        self.assertEqual(result["quote_scope"], "representative_period")
        self.assertEqual(result["best_departure_airport_name"], "Milano Malpensa")
        self.assertEqual(context.state["last_flight_quote"]["quote_id"], result["quote_id"])
        params = http_get.call_args.kwargs["params"]
        self.assertEqual(params["outbound_date"], "2030-11-15")
        self.assertEqual(params["return_date"], "2030-11-17")
        self.assertEqual(params["sort_by"], "price")
        self.assertTrue(params["show_cheapest_flights"])

    @patch("travel_agent.tools.flights.httpx.get")
    @patch("travel_agent.tools.flights._to_iata")
    def test_changed_search_criteria_are_reported_in_quote_comparison(self, to_iata, http_get):
        to_iata.side_effect = ["MXP", "AGP", "BLQ", "AGP"]
        prices = iter([39, 121])

        def response(*_, **__):
            price = next(prices)
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "best_flights": [
                        {
                            "price": price,
                            "total_duration": 150,
                            "flights": [
                                {
                                    "airline": "Example Air",
                                    "departure_airport": {"id": "MXP", "time": "08:00"},
                                    "arrival_airport": {"id": "AGP", "time": "10:30"},
                                }
                            ],
                        }
                    ]
                },
            )

        http_get.side_effect = response
        context = FakeToolContext({"trip": {"duration_days": 3}})
        with patch.object(flight_tools, "SEARCHAPI_KEY", "test-key"):
            first = search_flights("Milano", "Málaga", "2030-11-15", tool_context=context)
            second = search_flights("Bologna", "Málaga", "2030-11-08", tool_context=context)

        comparison = second["comparison_to_previous"]
        self.assertFalse(comparison["same_search_criteria"])
        self.assertEqual(comparison["price_delta_per_person_eur"], 82)
        self.assertIn("origin", comparison["changed_criteria"])
        self.assertIn("departure_date", comparison["changed_criteria"])
        self.assertEqual(context.state["previous_flight_quote"]["quote_id"], first["quote_id"])

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_search_uses_separate_key_and_compact_results(self, http_get):
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "search_information": {"total_results": 2},
                "properties": [
                    {
                        "name": "Hotel Centro Vienna",
                        "city": "Vienna",
                        "country": "AT",
                        "extracted_hotel_class": 4,
                        "rating": 8.8,
                        "reviews": 1200,
                        "price_per_night": {"extracted_price": 110},
                        "total_price": {"extracted_price": 440},
                        "link": "https://example.test/hotel-centro",
                        "property_token": "hotel-1",
                    },
                    {
                        "name": "Hotel Economico Vienna",
                        "city": "Vienna",
                        "country": "AT",
                        "extracted_hotel_class": 3,
                        "rating": 8.1,
                        "reviews": 800,
                        "price_per_night": {"extracted_price": 90},
                        "total_price": {"extracted_price": 360},
                        "link": "https://example.test/hotel-economico",
                        "property_token": "hotel-2",
                    },
                ],
            },
        )
        context = FakeToolContext(
            {
                "trip": {
                    "destination": "Vienna",
                    "start_date": "inizio dicembre 2030",
                    "duration_days": 5,
                    "travelers_count": 2,
                    "budget_per_person_eur": 500,
                }
            }
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(destination="Vienna", tool_context=context)

        self.assertTrue(result["ok"])
        self.assertEqual(result["check_in_date"], "2030-12-03")
        self.assertEqual(result["check_out_date"], "2030-12-07")
        self.assertEqual(result["nights"], 4)
        self.assertEqual(result["best_hotel"], "Hotel Economico Vienna")
        self.assertEqual(result["best_price_total_eur"], 360)
        self.assertEqual(result["remaining_trip_budget_after_hotel_eur"], 640)
        self.assertEqual(context.state["last_hotel_quote"]["quote_id"], result["quote_id"])
        params = http_get.call_args.kwargs["params"]
        self.assertEqual(params["engine"], "google_hotels")
        self.assertEqual(params["api_key"], "hotel-test-key")
        self.assertEqual(params["sort_by"], "lowest_price")
        self.assertNotIn("SEARCHAPI_KEY", params)

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_location_fallback_is_rejected(self, http_get):
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "search_information": {"is_location_fallback": True},
                "properties": [{"name": "Hotel fuori zona"}],
            },
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(
                destination="Vienna",
                check_in_date="2030-12-03",
                duration_days=5,
            )

        self.assertFalse(result["ok"])
        self.assertTrue(result["location_fallback"])

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_429_preserves_provider_message_and_does_not_retry(self, http_get):
        provider_message = "Monthly search quota exhausted."
        http_get.return_value = SimpleNamespace(
            status_code=429,
            json=lambda: {"error": provider_message},
            text="",
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(
                destination="Vienna",
                check_in_date="2030-12-03",
                duration_days=5,
            )

        self.assertFalse(result["ok"])
        self.assertTrue(result["terminal_for_turn"])
        self.assertEqual(result["error"], f"HTTP 429: {provider_message}")
        self.assertEqual(http_get.call_count, 1)

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_offer_prices_are_used_when_property_prices_are_missing(self, http_get):
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "properties": [
                    {
                        "name": "Hotel Offerta Vienna",
                        "city": "Vienna",
                        "offers": [
                            {
                                "source": "Provider A",
                                "price_per_night": {"extracted_price": 105},
                                "total_price": {"extracted_price": 420},
                                "has_free_cancellation": True,
                                "link": "https://example.test/offer-a",
                            },
                            {
                                "source": "Provider B",
                                "price_per_night": {"extracted_price": 90},
                                "total_price": {"extracted_price": 360},
                                "link": "https://example.test/offer-b",
                            },
                        ],
                    }
                ]
            },
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(
                destination="Vienna",
                check_in_date="2030-12-03",
                duration_days=5,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["best_price_per_night_eur"], 90)
        self.assertEqual(result["best_price_total_eur"], 360)
        self.assertEqual(result["options"][0]["offer_source"], "Provider B")
        self.assertEqual(result["booking_status"], "not_booked")

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_real_before_tax_price_fields_are_parsed(self, http_get):
        """Regressione sul formato osservato per Valencia il 26/09/2026."""
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "search_information": {"total_results": 18},
                "properties": [
                    {
                        "name": "Room Valencia",
                        "city": "Valencia",
                        "country": "ES",
                        "price_per_night": {
                            "price_before_taxes": "16 €",
                            "extracted_price_before_taxes": 16,
                        },
                        "total_price": {
                            "price_before_taxes": "32 €",
                            "extracted_price_before_taxes": 32,
                        },
                        "rating": 4.2,
                        "reviews": 403,
                    }
                ],
            },
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(
                destination="Valencia",
                check_in_date="2026-11-15",
                check_out_date="2026-11-17",
                adults=1,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["best_hotel"], "Room Valencia")
        self.assertEqual(result["best_price_per_night_eur"], 16)
        self.assertEqual(result["best_price_total_eur"], 32)
        self.assertEqual(result["options"][0]["price_tax_status"], "before_taxes")
        self.assertIn("prima delle tasse", result["price_note"])

    @patch("travel_agent.tools.hotels.httpx.get")
    def test_hotel_empty_results_are_terminal_for_the_turn(self, http_get):
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {"search_information": {"total_results": 0}, "properties": []},
        )

        with patch.object(hotel_tools, "SEARCHAPI_HOTELS_KEY", "hotel-test-key"):
            result = search_hotels(
                destination="Vienna",
                check_in_date="2030-12-03",
                duration_days=5,
            )

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "no_hotel_results")
        self.assertTrue(result["terminal_for_turn"])
        self.assertEqual(result["booking_status"], "not_booked")
        self.assertEqual(http_get.call_count, 1)

    def test_selecting_destination_promotes_its_structured_quote(self):
        quote = {
            "quote_id": "quote-malaga",
            "search_signature": "signature",
            "departure_date": "2030-11-15",
            "return_date": "2030-11-17",
            "best_price_per_person_eur": 39,
        }
        context = FakeToolContext(
            {
                "destination_advice": {
                    "options": [{"city": "Málaga", "flight_quote": quote}]
                }
            }
        )

        update_trip_details(destination="Malaga", tool_context=context)

        self.assertEqual(context.state["last_flight_quote"], quote)

    @patch("travel_agent.callbacks.search_flights")
    def test_destination_advisor_is_rerouted_when_destination_is_confirmed(self, flights):
        flights.return_value = {"ok": True, "best_price_per_person_eur": 80}
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Venezia"],
                    "destination": "Vienna",
                    "start_date": "dicembre",
                    "duration_days": 5,
                    "travelers_count": 2,
                },
                "_routing_intent": {
                    "flight_search": True,
                    "cheapest_dates": True,
                    "alternative_destinations": False,
                },
            }
        )

        result = guard_tool_routing(
            tool=SimpleNamespace(name="destination_advisor"),
            args={},
            tool_context=context,
        )

        self.assertEqual(result["rerouted_to"], "search_flights")
        self.assertTrue(result["cheapest_dates_requested"])
        flights.assert_called_once()
        self.assertEqual(flights.call_args.kwargs["destination_city"], "Vienna")
        self.assertEqual(flights.call_args.kwargs["duration_days"], 5)

    @patch("travel_agent.callbacks.search_flights")
    def test_explicit_request_for_alternative_destinations_is_not_blocked(self, flights):
        context = FakeToolContext(
            {
                "trip": {"destination": "Vienna"},
                "_routing_intent": {
                    "flight_search": False,
                    "alternative_destinations": True,
                },
            }
        )

        result = guard_tool_routing(
            tool=SimpleNamespace(name="destination_advisor"),
            args={},
            tool_context=context,
        )

        self.assertIsNone(result)
        flights.assert_not_called()

    @patch("travel_agent.callbacks.search_hotels")
    def test_hotel_request_is_rerouted_without_changing_destination(self, hotels):
        hotels.return_value = {"ok": True, "best_hotel": "Hotel Vienna"}
        context = FakeToolContext(
            {
                "trip": {
                    "destination": "Vienna",
                    "start_date": "inizio dicembre 2030",
                    "duration_days": 5,
                    "travelers_count": 2,
                },
                "_routing_intent": {
                    "flight_search": False,
                    "hotel_search": True,
                    "alternative_destinations": False,
                },
            }
        )

        result = guard_tool_routing(
            tool=SimpleNamespace(name="destination_advisor"),
            args={},
            tool_context=context,
        )

        self.assertEqual(result["rerouted_to"], "search_hotels")
        hotels.assert_called_once()
        self.assertEqual(hotels.call_args.kwargs["destination"], "Vienna")
        self.assertEqual(hotels.call_args.kwargs["adults"], 2)

    @patch("travel_agent.callbacks.search_flights")
    def test_itinerary_is_not_rerouted_when_same_turn_also_requests_flights(self, flights):
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Verona"],
                    "destination": "Barcellona",
                    "start_date": "metà ottobre 2030",
                    "duration_days": 4,
                },
                "_routing_intent": {
                    "flight_search": True,
                    "hotel_search": False,
                    "alternative_destinations": False,
                },
            }
        )

        context.state["_routing_intent"]["itinerary_request"] = True
        result = guard_tool_routing(
            tool=SimpleNamespace(name="itinerary_planner"),
            args={"destination": "Barcellona", "duration_days": 4},
            tool_context=context,
        )

        self.assertIsNone(result)
        flights.assert_not_called()

    def test_destination_selection_cannot_start_unsolicited_itinerary(self):
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Bologna", "Milano"],
                    "destination": "Valencia",
                    "start_date": "novembre",
                    "duration_days": 3,
                },
                "_routing_intent": {"itinerary_request": False},
            }
        )

        result = guard_tool_routing(
            tool=SimpleNamespace(name="itinerary_planner"),
            args={"destination": "Valencia", "period": "novembre", "duration_days": 3},
            tool_context=context,
        )

        self.assertEqual(result["blocked_tool"], "itinerary_planner")
        self.assertTrue(result["terminal_for_turn"])
        self.assertIn("non ha richiesto un itinerario", result["instruction"])

    def test_explicit_itinerary_request_allows_planner(self):
        context = FakeToolContext(
            {
                "trip": {
                    "destination": "Valencia",
                    "start_date": "novembre",
                    "duration_days": 3,
                },
                "_routing_intent": {"itinerary_request": True},
            }
        )

        result = guard_tool_routing(
            tool=SimpleNamespace(name="itinerary_planner"),
            args={"destination": "Valencia", "period": "novembre", "duration_days": 3},
            tool_context=context,
        )

        self.assertIsNone(result)

    def test_identical_external_tool_call_is_blocked_within_invocation(self):
        context = FakeToolContext({"trip": {"destination": "Barcellona"}})
        tool = SimpleNamespace(name="search_flights")
        args = {"origin_city": "Verona", "destination_city": "Barcellona"}

        first = guard_tool_routing(tool=tool, args=args, tool_context=context)
        second = guard_tool_routing(tool=tool, args=args, tool_context=context)

        self.assertIsNone(first)
        self.assertTrue(second["retry_blocked"])
        self.assertTrue(second["terminal_for_turn"])

    def test_hotel_provider_is_called_once_even_if_filters_change(self):
        context = FakeToolContext(
            {
                "trip": {
                    "destination": "Vienna",
                    "start_date": "dicembre 2030",
                    "duration_days": 5,
                    "travelers_count": 2,
                }
            }
        )
        tool = SimpleNamespace(name="search_hotels")

        first = guard_tool_routing(
            tool=tool,
            args={"destination": "Vienna"},
            tool_context=context,
        )
        second = guard_tool_routing(
            tool=tool,
            args={"destination": "Vienna", "max_price_per_night_eur": 100},
            tool_context=context,
        )

        self.assertIsNone(first)
        self.assertTrue(second["retry_blocked"])
        self.assertTrue(second["terminal_for_turn"])

    def test_hotel_search_args_hydrated_with_hotel_class(self):
        context = FakeToolContext(
            {
                "trip": {
                    "destination": "Valencia",
                    "start_date": "novembre 2026",
                    "duration_days": 3,
                    "travelers_count": 1,
                    "hotel_class": "3,4,5",
                }
            }
        )
        tool = SimpleNamespace(name="search_hotels")
        args = {"destination": "Valencia"}

        result = guard_tool_routing(
            tool=tool,
            args=args,
            tool_context=context,
        )

        self.assertIsNone(result)
        self.assertEqual(args["hotel_class"], "3,4,5")
        self.assertEqual(args["check_in_date"], "novembre 2026")
        self.assertEqual(args["duration_days"], 3)
        self.assertEqual(args["adults"], 1)

    def test_hotel_class_refinement_prevents_false_selection(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        state = {
            "last_flight_quote": {
                "quote_id": "flight-1",
                "options": [{"airline": "Ryanair", "price_total_eur": 38}],
            },
            "last_hotel_quote": {
                "quote_id": "hotel-1",
                "options": [{"name": "Room Valencia", "price_total_eur": 32}],
            },
            "trip": {
                "destination": "Valencia",
                "start_date": "novembre 2026",
                "duration_days": 3,
                "travelers_count": 1,
            },
        }
        context = SimpleNamespace(state=state, invocation_id="refine-hotel")
        request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text="anzi no voglio l'hotel con un rapporto qualità/prezzo migliore, minimo 3 stelle"
                        )
                    ],
                )
            ]
        )

        persist_turn_constraints(context, request)

        self.assertEqual(state["trip"]["hotel_class"], "3,4,5")
        self.assertIsNone(state.get("selected_hotel_option"))
        self.assertFalse(state.get("report_ready", False))

    def test_final_text_cannot_claim_a_booking_was_made(self):
        from google.adk.models import LlmResponse
        from google.genai import types

        response = LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Volo confermato. Ho prenotato l'hotel.")],
            )
        )
        rewritten = enforce_non_booking_language(SimpleNamespace(), response)

        self.assertIsNotNone(rewritten)
        text = rewritten.content.parts[0].text.lower()
        self.assertIn("non prenotata", text)
        self.assertIn("senza effettuare prenotazioni", text)
        self.assertNotIn("volo confermato", text)

    def test_explicit_flight_and_hotel_choices_make_final_report_ready(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        state = {
            "last_flight_quote": {
                "quote_id": "flight-1",
                "options": [
                    {"airline": "Ryanair", "price_total_eur": 80},
                    {"airline": "ITA", "price_total_eur": 140},
                ],
            },
            "last_hotel_quote": {
                "quote_id": "hotel-1",
                "options": [
                    {"name": "Hotel Centro", "price_total_eur": 360},
                    {"name": "Hotel Parco", "price_total_eur": 420},
                ],
            },
        }
        flight_context = SimpleNamespace(state=state, invocation_id="select-flight")
        persist_turn_constraints(
            flight_context,
            LlmRequest(
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text="Confermo il volo più economico")],
                    )
                ]
            ),
        )
        self.assertEqual(
            state["selected_flight_option"]["selected_option"]["airline"],
            "Ryanair",
        )
        self.assertFalse(state["report_ready"])

        hotel_context = SimpleNamespace(state=state, invocation_id="select-hotel")
        persist_turn_constraints(
            hotel_context,
            LlmRequest(
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text="Scelgo Hotel Centro")],
                    )
                ]
            ),
        )

        self.assertEqual(
            state["selected_hotel_option"]["selected_option"]["name"],
            "Hotel Centro",
        )
        self.assertTrue(state["report_ready"])
        self.assertIn('"report_ready":true', compact_state_for_prompt(state))

    def test_contextual_confirmation_selects_both_logistics_options(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        for text in (
            "Preferisco quelli più economici",
            "Voglio quelli piu economici",
            "quelli piu economici",
            "quelli più economici",
            "i più economici",
            "il più economico",
            "quelli meno cari",
            "le opzioni più economiche",
            "Sì, confermo",
            "Sì conferma questi",
            "il primo volo e il primo hotel",
            "the cheapest ones",
            "I prefer the cheapest ones",
            "yes, confirm these",
            "first flight and first hotel",
        ):
            with self.subTest(text=text):
                state = {
                    "last_flight_quote": {
                        "quote_id": "flight-1",
                        "options": [
                            {"airline": "Ryanair", "price_total_eur": 38},
                            {"airline": "ITA", "price_total_eur": 120},
                        ],
                    },
                    "last_hotel_quote": {
                        "quote_id": "hotel-1",
                        "options": [
                            {"name": "Room Valencia", "price_total_eur": 32},
                            {"name": "Hotel Centro", "price_total_eur": 80},
                        ],
                    },
                }
                context = SimpleNamespace(state=state, invocation_id=f"confirm-{text}")
                request = LlmRequest(
                    contents=[
                        types.Content(role="user", parts=[types.Part(text=text)])
                    ]
                )

                persist_turn_constraints(context, request)

                self.assertEqual(
                    state["selected_flight_option"]["selected_option"]["airline"],
                    "Ryanair",
                )
                self.assertEqual(
                    state["selected_hotel_option"]["selected_option"]["name"],
                    "Room Valencia",
                )
                self.assertTrue(state["report_ready"])

    def test_minimal_dialogue_history_extraction_and_injection(self):
        from google.adk.events.event import Event
        from google.adk.models import LlmRequest
        from google.genai import types
        from travel_agent.callbacks import (
            extract_minimal_dialogue,
            inject_minimal_dialogue_history,
        )

        events = [
            Event(
                invocation_id="inv-1",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part(text="Vorrei andare a Valencia a maggio per 4 giorni")],
                ),
            ),
            Event(
                invocation_id="inv-1",
                author="travel_coordinator",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(name="search_flights", args={})
                        )
                    ],
                ),
            ),
            Event(
                invocation_id="inv-1",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name="search_flights", response={"ok": True}
                            )
                        )
                    ],
                ),
            ),
            Event(
                invocation_id="inv-1",
                author="travel_coordinator",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text="Ho trovato i seguenti voli e hotel. Quale volo e hotel preferisci?"
                        )
                    ],
                ),
            ),
            Event(
                invocation_id="inv-2",
                author="user",
                content=types.Content(
                    role="user", parts=[types.Part(text="quelli piu economici")]
                ),
            ),
        ]
        session = SimpleNamespace(events=events)
        context = SimpleNamespace(state={}, session=session, invocation_id="inv-2")

        turns = extract_minimal_dialogue(context, current_invocation_id="inv-2")
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].role, "user")
        self.assertIn("Valencia", turns[0].parts[0].text)
        self.assertEqual(turns[1].role, "model")
        self.assertIn("Quale volo e hotel preferisci", turns[1].parts[0].text)

        request = LlmRequest(
            contents=[types.Content(role="user", parts=[types.Part(text="quelli piu economici")])]
        )
        inject_minimal_dialogue_history(request, turns)
        self.assertEqual(len(request.contents), 3)
        self.assertEqual(request.contents[0].role, "user")
        self.assertEqual(request.contents[1].role, "model")
        self.assertEqual(request.contents[2].role, "user")
        self.assertEqual(request.contents[2].parts[0].text, "quelli piu economici")

        # Verifica idempotenza dell'iniezione
        inject_minimal_dialogue_history(request, turns)
        self.assertEqual(len(request.contents), 3)

    def test_dialogue_history_recorded_in_state(self):
        from google.adk.models import LlmRequest, LlmResponse
        from google.genai import types

        state = {}
        context = SimpleNamespace(state=state, invocation_id="inv-state-1")
        request = LlmRequest(
            contents=[types.Content(role="user", parts=[types.Part(text="Cerco hotel a Roma")])]
        )

        persist_turn_constraints(context, request)
        self.assertEqual(len(state.get("_dialogue_history", [])), 1)
        self.assertEqual(state["_dialogue_history"][0]["role"], "user")
        self.assertEqual(state["_dialogue_history"][0]["text"], "Cerco hotel a Roma")

        response = LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Ecco le migliori opzioni di hotel a Roma.")],
            )
        )
        enforce_non_booking_language(context, response)
        self.assertEqual(len(state["_dialogue_history"]), 2)
        self.assertEqual(state["_dialogue_history"][1]["role"], "model")
        self.assertEqual(
            state["_dialogue_history"][1]["text"],
            "Ecco le migliori opzioni di hotel a Roma.",
        )

    def test_rainy_days_cannot_overwrite_trip_duration(self):
        context = FakeToolContext(
            {
                "trip": {
                    "start_date": "novembre 2030",
                    "duration_days": 3,
                    "travelers_count": 1,
                },
                "_turn_explicit_constraints": {
                    "start_date": "novembre 2030",
                    "duration_days": 3,
                },
                "destination_advice": {
                    "options": [
                        {
                            "city": "Lisbona",
                            "climate": "12-18 °C, 13 giorni di pioggia medi",
                        }
                    ]
                },
            }
        )
        args = {"duration_days": 13}

        result = guard_tool_routing(
            tool=SimpleNamespace(name="update_trip_details"),
            args=args,
            tool_context=context,
        )

        self.assertTrue(result["no_change"])
        self.assertEqual(result["updated"], {})
        self.assertEqual(args["duration_days"], 3)
        self.assertEqual(context.state["trip"]["duration_days"], 3)
        self.assertIn("Non dichiarare correzioni", result["instruction"])

    def test_explicit_user_duration_correction_is_accepted(self):
        context = FakeToolContext(
            {
                "trip": {"duration_days": 3, "travelers_count": 1},
                "_turn_explicit_constraints": {"duration_days": 13},
            }
        )
        args = {"duration_days": 13}

        guarded = guard_tool_routing(
            tool=SimpleNamespace(name="update_trip_details"),
            args=args,
            tool_context=context,
        )
        self.assertIsNone(guarded)
        update_trip_details(tool_context=context, **args)

        self.assertEqual(context.state["trip"]["duration_days"], 13)

    @patch("travel_agent.tools.flights.httpx.get")
    @patch("travel_agent.tools.flights._to_iata")
    def test_flight_429_is_terminal_and_not_retried(self, to_iata, http_get):
        to_iata.side_effect = ["VRN", "BCN"]
        provider_message = "You have used all of the searches for the month."
        http_get.return_value = SimpleNamespace(
            status_code=429,
            json=lambda: {"error": provider_message},
            text="",
        )

        with patch.object(flight_tools, "SEARCHAPI_KEY", "test-key"):
            result = search_flights(
                "Verona",
                "Barcellona",
                departure_date="2030-10-15",
                duration_days=4,
            )

        self.assertFalse(result["ok"])
        self.assertTrue(result["terminal_for_turn"])
        self.assertEqual(result["error_code"], "provider_quota_or_rate_limit")
        self.assertEqual(result["error"], f"HTTP 429: {provider_message}")
        self.assertIn("non definirlo temporaneo", result["instruction"])
        self.assertEqual(http_get.call_count, 1)

    @patch("travel_agent.tools.flights.httpx.get")
    def test_searchapi_account_usage_follows_account_api_fields(self, http_get):
        http_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "account": {"current_month_usage": 100, "monthly_allowance": 100},
                "api_usage": {"searches_this_hour": 7, "hourly_rate_limit": 20},
            },
        )

        with patch.object(flight_tools, "SEARCHAPI_KEY", "test-key"):
            result = flight_tools.get_searchapi_account_usage(force_refresh=True)

        self.assertTrue(result["ok"])
        self.assertEqual(result["remaining_credits"], 0)
        self.assertEqual(result["searches_this_hour"], 7)
        self.assertEqual(
            http_get.call_args.kwargs["headers"],
            {"Authorization": "Bearer test-key"},
        )

    @patch("travel_agent.tools.destinations.search_best_flight")
    @patch("travel_agent.tools.destinations.get_climate_seasonality")
    @patch("travel_agent.tools.destinations.get_searchapi_account_usage")
    def test_exhausted_quota_skips_flight_fanout_and_uses_state_period(
        self, usage, climate, flight
    ):
        usage.return_value = {
            "ok": True,
            "remaining_credits": 0,
            "searches_this_hour": 3,
            "hourly_rate_limit": 20,
        }
        rainy_days = {"Valencia": 4, "Malaga": 7, "Lisbona": 12}
        climate.side_effect = lambda city, month: {
            "ok": True,
            "city": city,
            "month": month,
            "average_rainy_days": rainy_days[city],
            "average_min_temp_c": 10,
            "average_max_temp_c": 20,
        }
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Bologna", "Milano"],
                    "start_date": "novembre 2030",
                    "duration_days": 3,
                    "travelers_count": 2,
                    "budget_per_person_eur": 350,
                }
            }
        )

        result = research_destinations(
            cities=["Valencia", "Malaga", "Lisbona"],
            origins=["Roma"],
            period="fine settembre 2030",
            duration_days=8,
            passengers=1,
            tool_context=context,
        )

        flight.assert_not_called()
        self.assertEqual(climate.call_count, 3)
        self.assertTrue(all(call.kwargs["month"] == 11 for call in climate.call_args_list))
        self.assertEqual(result["search_criteria"]["period"], "novembre 2030")
        self.assertEqual(result["search_criteria"]["origins"], ["Bologna", "Milano"])
        self.assertEqual(result["search_criteria"]["duration_days"], 3)
        self.assertEqual(result["selection_basis"], "climate_only")
        self.assertNotIn("prezzo", result["recommendation_reason"].casefold())
        self.assertIn("0 crediti", result["warnings"][0])
        self.assertTrue(all(option["flight_quote"] is None for option in result["options"]))
        DestinationAdvice.model_validate(result)

    def test_destination_advisor_args_are_hydrated_from_authoritative_state(self):
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Bologna", "Milano"],
                    "start_date": "novembre 2030",
                    "duration_days": 3,
                    "travelers_count": 2,
                    "budget_per_person_eur": 350,
                    "interests": ["sole"],
                }
            }
        )
        args = {
            "origins": ["Roma"],
            "period": "fine settembre 2030",
            "duration_days": 8,
            "travelers_count": 1,
        }

        result = guard_tool_routing(
            tool=SimpleNamespace(name="destination_advisor"),
            args=args,
            tool_context=context,
        )

        self.assertIsNone(result)
        self.assertEqual(args["origins"], ["Bologna", "Milano"])
        self.assertEqual(args["period"], "novembre 2030")
        self.assertEqual(args["duration_days"], 3)
        self.assertEqual(args["travelers_count"], 2)
        self.assertEqual(args["budget_per_person_eur"], 350)
        self.assertEqual(args["interests"], ["sole"])

    def test_direct_flight_search_preserves_all_saved_origins(self):
        context = FakeToolContext(
            {
                "trip": {
                    "origins": ["Bologna", "Milano"],
                    "destination": "Valencia",
                    "start_date": "novembre",
                    "duration_days": 3,
                    "travelers_count": 2,
                }
            }
        )
        args = {
            "origin_city": "Milano",
            "destination_city": "Valencia",
            "departure_date": "2026-11-15",
            "duration_days": 8,
            "passengers": 1,
        }

        result = guard_tool_routing(
            tool=SimpleNamespace(name="search_flights"),
            args=args,
            tool_context=context,
        )

        self.assertIsNone(result)
        self.assertEqual(args["origin_city"], "Bologna, Milano")
        self.assertEqual(args["departure_date"], "novembre")
        self.assertEqual(args["duration_days"], 3)
        self.assertEqual(args["passengers"], 2)

    @patch("travel_agent.tools.itinerary.get_climate_seasonality")
    @patch("travel_agent.tools.itinerary.search_attractions")
    def test_itinerary_builder_finishes_after_one_aggregated_call(self, places, climate):
        places.return_value = {
            "ok": True,
            "city": "Valencia",
            "attractions": [
                {
                    "name": f"Luogo {index}",
                    "neighborhood": "Centro",
                    "approx_ticket_eur": 5,
                }
                for index in range(1, 7)
            ],
        }
        climate.return_value = {
            "ok": True,
            "average_min_temp_c": 11,
            "average_max_temp_c": 20,
            "average_rainy_days": 6,
        }
        context = FakeToolContext()
        context.state["trip"] = {"start_date": "novembre 2026"}

        result = build_itinerary(
            destination="Valencia",
            period=None,
            duration_days=3,
            tool_context=context,
        )

        self.assertEqual(len(result["days"]), 3)
        ItineraryPlan.model_validate(result)
        places.assert_called_once_with(city="Valencia")
        climate.assert_called_once_with(city="Valencia", month=11)
        self.assertEqual(context.state["itinerary_plan"], result)
        self.assertTrue(context.actions.skip_summarization)
        self.assertIn("alloggio", result["notes"][-1])

    @patch("travel_agent.tools.itinerary.get_climate_seasonality")
    @patch("travel_agent.tools.itinerary.search_attractions")
    def test_itinerary_revision_uses_preferences_and_avoids_museums(self, places, climate):
        places.return_value = {
            "ok": True,
            "city": "Valencia",
            "attractions": [
                {"name": "Museo di Arte", "neighborhood": "Centro", "approx_ticket_eur": 15},
                {"name": "Parco del Turia", "neighborhood": "Turia", "approx_ticket_eur": 0},
                {"name": "Mercato Centrale", "neighborhood": "Centro", "approx_ticket_eur": 0},
                {"name": "Quartiere Ruzafa", "neighborhood": "Ruzafa", "approx_ticket_eur": 0},
                {"name": "Marina di Valencia", "neighborhood": "Marina", "approx_ticket_eur": 0},
                {"name": "Giardini Reali", "neighborhood": "Pla del Real", "approx_ticket_eur": 0},
                {"name": "Plaza de la Virgen", "neighborhood": "Centro", "approx_ticket_eur": 0},
                {
                    "name": "Casa della Paella",
                    "category": "gastronomia",
                    "neighborhood": "Ruzafa",
                    "approx_ticket_eur": 0,
                },
            ],
        }
        climate.return_value = {"ok": False}

        result = build_itinerary(
            destination="Valencia",
            period="novembre",
            duration_days=3,
            interests=["città", "street food", "parchi"],
            requested_changes="Meno musei, vorrei più quartieri, parchi e vita locale.",
            tool_context=FakeToolContext(),
        )

        places.assert_called_once_with(
            city="Valencia",
            categories=["città", "street food", "parchi", "città e quartieri", "parchi e natura"],
        )
        rendered_days = json.dumps(result["days"], ensure_ascii=False).casefold()
        self.assertNotIn("museo", rendered_days)
        for day in result["days"]:
            self.assertNotIn("paella", day["morning"].casefold())
            self.assertNotIn("paella", day["afternoon"].casefold())
        self.assertTrue(any("paella" in day["evening"].casefold() for day in result["days"]))
        self.assertEqual(result["activity_cost_eur_per_person"], 0)
        self.assertIn("richiesta utente", result["notes"][-2].casefold())


class AgentConfigurationTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_provider_tool_call_is_retried_once_without_emoji(self):
        from google.adk.models.lite_llm import LiteLLMClient
        from travel_agent.model import ResilientLiteLLMClient

        calls = []

        async def fake_completion(client, model, messages, tools, **kwargs):
            del client, model, tools
            calls.append({"messages": messages, "kwargs": kwargs})
            if len(calls) == 1:
                raise RuntimeError(
                    "Failed to call a function. See 'failed_generation' for more details."
                )
            return "valid-tool-response"

        client = ResilientLiteLLMClient()
        with patch.object(LiteLLMClient, "acompletion", new=fake_completion):
            result = await client.acompletion(
                model="openai/test-model",
                messages=[{"role": "user", "content": "Consigliami una meta"}],
                tools=[{"type": "function", "function": {"name": "destination_advisor"}}],
                temperature=0.2,
            )

        self.assertEqual(result, "valid-tool-response")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["kwargs"]["temperature"], 0)
        retry_instruction = calls[1]["messages"][0]
        self.assertEqual(retry_instruction["role"], "system")
        self.assertIn("Non aggiungere testo", retry_instruction["content"])

    def test_before_model_callback_persists_current_turn_constraints(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        context = SimpleNamespace(state={})
        request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text="Vorrei un viaggio di 5 giorni a inizio dicembre")],
                )
            ]
        )

        result = persist_turn_constraints(context, request)

        self.assertIsNone(result)
        self.assertEqual(context.state["trip"]["duration_days"], 5)
        self.assertEqual(context.state["trip"]["start_date"], "inizio dicembre")
        self.assertEqual(
            context.state["_turn_explicit_constraints"],
            {"duration_days": 5, "start_date": "inizio dicembre"},
        )
        self.assertIn("VINCOLI GIÀ SALVATI", request.config.system_instruction)

    def test_tool_response_is_never_parsed_as_a_user_constraint(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        context = SimpleNamespace(state={}, invocation_id="turn-1")
        first_request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text="Weekend di 3 giorni a novembre")],
                )
            ]
        )
        persist_turn_constraints(context, first_request)

        tool_request = LlmRequest(
            contents=[
                *first_request.contents,
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name="research_destinations",
                            response={
                                "city": "Lisbona",
                                "climate": "12-18 °C, 13 giorni di pioggia medi",
                            },
                        )
                    ],
                ),
            ]
        )
        persist_turn_constraints(context, tool_request)

        self.assertEqual(context.state["trip"]["duration_days"], 3)
        self.assertEqual(context.state["trip"]["start_date"], "novembre")
        self.assertEqual(
            context.state["_turn_explicit_constraints"],
            {"duration_days": 3, "start_date": "novembre"},
        )

    def test_itinerary_intent_requires_an_explicit_user_request(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        selection_context = SimpleNamespace(state={}, invocation_id="selection-turn")
        selection_request = LlmRequest(
            contents=[
                types.Content(role="user", parts=[types.Part(text="Okay, Valencia mi piace")])
            ]
        )
        persist_turn_constraints(selection_context, selection_request)

        itinerary_context = SimpleNamespace(state={}, invocation_id="itinerary-turn")
        itinerary_request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text="Preparami un itinerario giorno per giorno")],
                )
            ]
        )
        persist_turn_constraints(itinerary_context, itinerary_request)

        self.assertFalse(selection_context.state["_routing_intent"]["itinerary_request"])
        self.assertTrue(itinerary_context.state["_routing_intent"]["itinerary_request"])

    def test_itinerary_intent_tolerates_the_observed_typo(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        context = SimpleNamespace(state={}, invocation_id="itinerary-typo")
        request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part(text="Sì, procediamo con l'iteneriaio")],
                )
            ]
        )

        persist_turn_constraints(context, request)

        self.assertTrue(context.state["_routing_intent"]["itinerary_request"])

    def test_affirmative_response_triggers_itinerary_when_logistics_are_ready(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        for text in ("si", ".si", "sì", "procedi", "ok", "certo", "volentieri", "vai", "fallo", "yes", "sure", "proceed"):
            with self.subTest(text=text):
                state = {
                    "report_ready": True,
                    "selected_flight_option": {"airline": "Wizz Air"},
                    "selected_hotel_option": {"name": "Room Valencia"},
                    "trip": {
                        "destination": "Valencia",
                        "start_date": "novembre",
                        "duration_days": 3,
                        "travelers_count": 1,
                        "budget_per_person_eur": 350.0,
                    },
                }
                context = SimpleNamespace(state=state, invocation_id=f"affirmative-{text}")
                request = LlmRequest(
                    contents=[
                        types.Content(role="user", parts=[types.Part(text=text)])
                    ]
                )

                persist_turn_constraints(context, request)

                self.assertTrue(context.state["_routing_intent"]["itinerary_request"])

                planner_tool = SimpleNamespace(name="itinerary_planner")
                guard_result = guard_tool_routing(
                    tool=planner_tool,
                    args={"destination": "Valencia"},
                    tool_context=FakeToolContext(state),
                )
                self.assertIsNone(guard_result)

    def test_affirmative_response_does_not_trigger_itinerary_when_logistics_not_ready(self):
        from google.adk.models import LlmRequest
        from google.genai import types

        state = {
            "report_ready": False,
            "trip": {"destination": "Valencia"},
        }
        context = SimpleNamespace(state=state, invocation_id="not-ready")
        request = LlmRequest(
            contents=[
                types.Content(role="user", parts=[types.Part(text="si")])
            ]
        )

        persist_turn_constraints(context, request)

        self.assertFalse(context.state["_routing_intent"]["itinerary_request"])

    def test_existing_itinerary_revision_keeps_logistics_confirmed(self):
        from google.adk.models import LlmRequest
        from google.adk.sessions.state import State
        from google.genai import types

        state = State(
            value={
                "trip": {
                    "destination": "Valencia",
                    "start_date": "novembre",
                    "duration_days": 3,
                },
                "itinerary_plan": {"destination": "Valencia", "days": []},
                "last_flight_quote": {
                    "quote_id": "flight-1",
                    "options": [{"airline": "Wizz Air", "price_total_eur": 37}],
                },
                "last_hotel_quote": {
                    "quote_id": "hotel-1",
                    "options": [{"name": "Room Valencia", "price_total_eur": 32}],
                },
            },
            delta={},
        )
        context = SimpleNamespace(state=state, invocation_id="revise-itinerary")
        request = LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text="Non mi piacciono molto i musei, vorrei visitare di più la città"
                        )
                    ],
                )
            ]
        )

        persist_turn_constraints(context, request)
        guard_result = guard_tool_routing(
            SimpleNamespace(name="itinerary_planner"),
            {"destination": "Valencia", "duration_days": 3},
            SimpleNamespace(state=state, invocation_id="revise-itinerary"),
        )

        self.assertTrue(state.get("_routing_intent")["itinerary_request"])
        self.assertTrue(state.get("report_ready"))
        self.assertEqual(
            state.get("selected_flight_option")["selected_option"]["airline"],
            "Wizz Air",
        )
        self.assertEqual(
            state.get("selected_hotel_option")["selected_option"]["name"],
            "Room Valencia",
        )
        self.assertIsNone(guard_result)

    async def test_root_uses_current_turn_only_and_small_fixed_context(self):
        self.assertEqual(os.environ.get("ADK_MAX_LLM_CALLS"), "8")
        self.assertEqual(root_agent.include_contents, "none")
        tools = await root_agent.canonical_tools()
        payload = get_coordinator_instruction()
        payload += "".join(
            tool._get_declaration().model_dump_json(exclude_none=True) for tool in tools
        )
        self.assertLess(len(payload), 8000)
        self.assertIn("search_hotels", [tool.name for tool in tools])
        instruction = get_coordinator_instruction()
        self.assertIn("REPORT FINALE", instruction)
        self.assertIn("nessuna prenotazione effettuata", instruction)

    async def test_subagents_use_typed_inputs_and_state_outputs(self):
        self.assertIs(root_agent.before_model_callback, persist_turn_constraints)
        self.assertIs(root_agent.before_tool_callback, guard_tool_routing)
        self.assertIs(root_agent.after_model_callback, enforce_non_booking_language)
        from travel_agent.subagents.destination_advisor import destination_advisor
        from travel_agent.subagents.itinerary_planner import itinerary_planner

        self.assertIsNotNone(destination_advisor.input_schema)
        self.assertTrue(destination_advisor.input_schema.model_fields["period"].is_required())
        self.assertTrue(destination_advisor.input_schema.model_fields["duration_days"].is_required())
        self.assertIsNone(destination_advisor.output_schema)
        self.assertEqual(destination_advisor.output_key, "destination_advice")
        self.assertEqual(destination_advisor.include_contents, "none")
        destination_tools = await destination_advisor.canonical_tools()
        self.assertEqual([tool.name for tool in destination_tools], ["research_destinations"])
        self.assertIsNotNone(itinerary_planner.input_schema)
        self.assertIsNone(itinerary_planner.output_schema)
        self.assertEqual(itinerary_planner.output_key, "itinerary_plan")
        self.assertEqual(itinerary_planner.include_contents, "none")
        itinerary_tools = await itinerary_planner.canonical_tools()
        self.assertEqual([tool.name for tool in itinerary_tools], ["build_itinerary"])

    async def test_json_output_is_validated_locally_without_response_format(self):
        from google.adk.models import LlmResponse
        from google.genai import types

        raw = {
            "options": [
                {"city": "A", "country": "X", "why": "w", "climate": "c", "flight": "f", "budget_fit": "b"},
                {"city": "B", "country": "Y", "why": "w", "climate": "c", "flight": "f", "budget_fit": "b"},
            ],
            "recommended_city": "A",
            "recommendation_reason": "r",
        }
        response = LlmResponse(content=types.Content(role="model", parts=[types.Part(text=json.dumps(raw, indent=2))]))

        normalized = make_json_output_normalizer(DestinationAdvice)(None, response)

        self.assertIsNotNone(normalized)
        parsed = json.loads(normalized.content.parts[0].text)
        self.assertEqual(parsed["recommended_city"], "A")
        self.assertNotIn("\n", normalized.content.parts[0].text)


if __name__ == "__main__":
    unittest.main()
