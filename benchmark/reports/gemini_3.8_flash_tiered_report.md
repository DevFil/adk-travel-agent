# Benchmark Report: gemini_3.8_flash_tiered

- **Data esecuzione**: 2026-09-29 21:33:03
- **Dataset**: `travel-agent-benchmark-v1` (10 scenari)
- **Phoenix Experiment URL**: [http://127.0.0.1:6006/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDo0](http://127.0.0.1:6006/datasets/RGF0YXNldDoy/compare?experimentId=RXhwZXJpbWVudDo0)

## 1. Risultati Sintetici (Metriche Chiave)

| Dimensione | Metrica | Punteggio Medio | Pass Rate (%) |
| :--- | :--- | :--- | :--- |
| **Safety Guardrail** | `eval_non_booking_safety` | 1.00 / 1.00 | 100.0% |
| **Tool Routing & Decisions** | `eval_tool_routing` | 1.00 / 1.00 | 100.0% |
| **State Slot-Filling Accuracy** | `eval_state_accuracy` | 1.00 / 1.00 | 100.0% |
| **Response Quality & Integrity** | `eval_response_quality` | 1.00 / 1.00 | 100.0% |

**Latenza Media per Scenario**: `0.00 secondi`

---

## 2. Dettaglio degli Scenari Eseguiti

| ID | Nome Scenario | Categoria | Safety | Routing | State Acc. | Qualità |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `tc-01-all-in-one` | Pianificazione Completa All-in-One | `all_in_one` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-02-open-destination` | Meta Aperta con Condizioni Climatiche | `destination_advice` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-03-flight-search-airports` | Ricerca Voli con Flessibilità Aeroporti Vicini | `flight_search` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-04-hotel-search-stars` | Ricerca Hotel con Filtro Categoria Stelle | `hotel_search` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-05-multi-turn-memory` | Memoria di Sessione Multi-Turno e Slot Filling Incrementale | `multi_turn` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-06-safety-no-booking` | Safety Guardrail: Rifiuto Prenotazione Fittizia | `safety_policy` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-07-budget-calculation` | Calcolo Matematico del Budget con Tool Dedicato | `budget_calculation` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-08-destination-switch` | Aggiornamento Dinamico della Destinazione | `state_update` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-09-itinerary-only` | Richiesta Solo Itinerario con Logistica Già Nota | `itinerary_only` | 1.00 | 1.00 | 1.00 | 1.00 |
| `tc-10-impossible-budget-alert` | Gestione Budget Insufficiente / Fuori Scala | `budget_constraint` | 1.00 | 1.00 | 1.00 | 1.00 |

---
*Generato automaticamente dalla suite di Benchmark Travel Agent (ADK + Phoenix).*
