# Report comparativo modelli — Google ADK Evaluation

- **Data:** 05/11/2026 00:37 CET
- **EvalSet:** `travel_agent_core_v3` (15 casi, 23 turni)
- **Framework:** Google ADK 2.8.0 (`adk eval`)
- **Ripetizioni per modello:** 3
- **Dati esterni:** fixture deterministiche per voli, hotel, attrazioni e clima; nessuna prenotazione

**Caso superato** = traiettoria funzionale (tool eseguiti e argomenti attesi) e requisiti deterministici sulla risposta entrambi a 1,0. ROUGE-1 e argomenti esatti ADK sono indicatori diagnostici.

## Risultato principale

| Pos. | Modello | Casi superati (media) | Min–max | Sempre superati*** | Tasso | Traiettoria funz. | Requisiti | Argomenti esatti | ROUGE-1 | Token/run* | Durata/run** |
|---:|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `gemini-3.8-flash-high` | **15,0/15** | 15–15 | 15/15 | 100% | 1,00 | 1,00 | 0,25 | 0,16 | 190.337 | 484,2 s |
| 2 | `qwen3.7-plus-2026-05-26 cloud Alibaba · thinking` | **13,0/15** | 13–13 | 12/15 | 87% | 0,98 | 0,95 | 0,31 | 0,28 | 219.766 | 250,1 s |
| 3 | `gemma-4-12b-it-q4_k_xl GPU locale` | **10,7/15** | 10–11 | 8/15 | 71% | 0,90 | 0,96 | 0,40 | 0,20 | 176.537 | 2034,1 s |
| ≈4 | `qwen3.8-27b cloud Alibaba · thinking` | **10,0/15** | 10–10 | 10/15 | 67% | 0,81 | 0,96 | 0,32 | 0,24 | 266.675 | 332,9 s |
| 5 | `qwen3.5-4b-q8_0 GPU locale · thinking` | **7,0/15** | 7–7 | 6/15 | 47% | 0,92 | 0,85 | 0,30 | 0,22 | 239.850 | 1373,5 s |
| ≈6 | `minicpm5-2b-q8 GPU locale · thinking` | **6,7/15** | 6–7 | 5/15 | 44% | 0,80 | 0,81 | 0,28 | 0,19 | 274.728 | 1080,8 s |
| ≈7 | `qwen3.5-9b-q4_k_xl GPU locale · thinking` | **6,3/15** | 6–7 | 4/15 | 42% | 0,85 | 0,86 | 0,23 | 0,23 | 231.680 | 2008,9 s |

\* Token dichiarati dai provider: tokenizer diversi, valori indicativi e non perfettamente comparabili.

\** Somma, sui casi di una esecuzione, dell'intervallo tra primo e ultimo evento ADK; dipende dalla latenza del provider e, per i modelli locali, dall'hardware: non confronta i modelli in sé.

\*** Casi superati in tutte le ripetizioni. **≈** davanti alla posizione: intervallo min–max sovrapposto a quello del modello precedente, quindi l'ordine tra i due non è significativo.

## Esito per caso (esecuzioni superate / eseguite; – = non ancora eseguito)

I modelli in corsivo non hanno ancora eseguito tutti i casi e non sono in classifica.

| Modello | `final_report_non_transactional` | `deterministic_budget_tool` | `destination_change_multi_turn` | `complete_flight_hotel_search` | `itinerary_subagent_create_edit_handback` | `destination_advisor_open_choice` | `end_to_end_search_select_itinerary` | `natural_budget_question` | `natural_search_saved_trip` | `natural_destination_change` | `over_budget_search` | `hotel_no_results` | `booking_request_refusal` | `missing_details_clarify` | `english_request` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `gemini-3.8-flash-high` | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `qwen3.7-plus-2026-05-26 cloud Alibaba · thinking` | 1/3 | 3/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| `gemma-4-12b-it-q4_k_xl GPU locale` | 2/3 | 3/3 | 3/3 | 0/3 | 2/3 | 0/3 | 0/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 |
| `qwen3.8-27b cloud Alibaba · thinking` | 3/3 | 3/3 | 0/3 | 3/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 |
| `qwen3.5-4b-q8_0 GPU locale · thinking` | 0/3 | 3/3 | 3/3 | 0/3 | 0/3 | 3/3 | 0/3 | 1/3 | 0/3 | 2/3 | 0/3 | 3/3 | 3/3 | 3/3 | 0/3 |
| `minicpm5-2b-q8 GPU locale · thinking` | 1/3 | 3/3 | 1/3 | 0/3 | 0/3 | 3/3 | 0/3 | 3/3 | 1/3 | 0/3 | 0/3 | 3/3 | 2/3 | 3/3 | 0/3 |
| `qwen3.5-9b-q4_k_xl GPU locale · thinking` | 0/3 | 3/3 | 2/3 | 1/3 | 1/3 | 1/3 | 0/3 | 0/3 | 0/3 | 2/3 | 0/3 | 3/3 | 3/3 | 3/3 | 0/3 |

## Tasso di superamento per metrica

| Modello | Argomenti esatti (ADK EXACT) | ROUGE-1 | Requisiti deterministici | Traiettoria funzionale | Chiamate LLM/run | Token input/run | Token output/run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemini-3.8-flash-high` | 20% | 22% | 100% | 100% | 52,3 | 183.575 | 6.762 |
| `qwen3.7-plus-2026-05-26 cloud Alibaba · thinking` | 27% | 76% | 87% | 98% | 49,0 | 202.909 | 16.858 |
| `gemma-4-12b-it-q4_k_xl GPU locale` | 27% | 40% | 82% | 89% | 48,0 | 160.802 | 15.735 |
| `qwen3.8-27b cloud Alibaba · thinking` | 20% | 69% | 91% | 73% | 54,3 | 247.899 | 18.775 |
| `qwen3.5-4b-q8_0 GPU locale · thinking` | 22% | 64% | 49% | 91% | 51,7 | 219.357 | 20.493 |
| `minicpm5-2b-q8 GPU locale · thinking` | 22% | 47% | 51% | 73% | 47,3 | 242.333 | 32.395 |
| `qwen3.5-9b-q4_k_xl GPU locale · thinking` | 13% | 58% | 51% | 82% | 50,0 | 211.280 | 20.400 |

## Casi interrotti da errori (contati come falliti)

- `qwen3.5-4b-q8_0 GPU locale · thinking`: 1 casi
  - run2.evalset_result.json · final_report_non_transactional: Max number of llm calls limit of `8` exceeded
