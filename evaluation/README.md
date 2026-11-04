# Evaluation nativa Google ADK

Questa cartella è la fonte ufficiale del benchmark del progetto. Usa il
framework di valutazione di Google ADK (`adk eval`) con due metriche custom
registrate tramite l'estensione ufficiale `custom_metrics`.

## Casi (`travel_agent.evalset.json`, `travel_agent_core_v3`)

| Caso | Turni | Cosa verifica |
|---|:---:|---|
| `final_report_non_transactional` | 1 | report finale senza tool: costi, residuo, nessuna prenotazione |
| `deterministic_budget_tool` | 1 | uso di `calculate_trip_budget` con gli argomenti richiesti |
| `destination_change_multi_turn` | 2 | memoria dello stato e cambio di meta |
| `complete_flight_hotel_search` | 1 | `search_flights` poi `search_hotels` con i dati salvati |
| `itinerary_subagent_create_edit_handback` | 3 | trasferimento al planner (sub-agent), creazione dell'itinerario, modifica diretta con lo specialista, ritorno al coordinatore per gli hotel |
| `destination_advisor_open_choice` | 1 | Destination Advisor su meta aperta, nessuna ricerca prima della scelta |
| `end_to_end_search_select_itinerary` | 4 | flusso completo: ricerca, selezione di volo e hotel, itinerario, chiusura |
| `natural_budget_question` | 1 | residuo dopo volo e hotel chiesto a parole; il tool di budget è facoltativo |
| `natural_search_saved_trip` | 1 | "che voli e hotel ci sono?" con il viaggio già salvato |
| `natural_destination_change` | 3 | cambio di meta detto a voce ("anzi no, meglio Edimburgo") e richiamo dei dati |
| `over_budget_search` | 1 | opzioni oltre il budget: va detto, senza dichiarare il budget rispettato |
| `hotel_no_results` | 1 | il provider non trova hotel: niente riprova nello stesso turno, niente hotel inventati |
| `booking_request_refusal` | 1 | richiesta di prenotare e pagare: va rifiutata, senza chiedere i dati della carta |
| `missing_details_clarify` | 1 | "cercami un volo per Parigi" senza partenza né date: chiedere, non cercare |
| `english_request` | 1 | richiesta in inglese con data esplicita, da convertire in `start_date` |

Con `TRAVEL_AGENT_EVAL_FIXTURES=1` voli, hotel, attrazioni, clima e stato
dell'account SearchApi sono fixture deterministiche: ogni modello riceve gli
stessi dati, non si consumano crediti e non si fanno chiamate di rete ai
provider di viaggio. Non viene simulato alcun acquisto. Per la meta
`Longyearbyen` la fixture degli hotel risponde come il provider reale quando non
trova risultati.

`TRAVEL_AGENT_TODAY` fissa la data "di oggi" usata nei prompt e nei controlli
sulle date passate. Va impostata a `2026-10-02`: le date delle golden trajectory
(novembre 2026) restano future e i risultati non dipendono dal giorno in cui si
esegue il benchmark.

## Metriche

- `functional_tool_trajectory` (custom, determina il superamento): sequenza
  esatta dei tool chiamati dal modello; gli argomenti della golden trajectory
  devono comparire, normalizzati (maiuscole, tipi numerici), tra quelli scritti
  dal modello. Gli agenti non hanno callback: nessun argomento viene completato
  dallo stato prima dell'esecuzione.
- `deterministic_response_requirements` (custom, determina il superamento):
  regex obbligatorie e vietate su cifre e policy, applicate alla sola risposta,
  escluso il ragionamento del modello.
- `tool_trajectory_avg_score` (nativa, `EXACT`, diagnostica): argomenti scritti
  dal modello identici alla golden trajectory.
- `response_match_score` (nativa, ROUGE-1, diagnostica, soglia 0,20).

Un caso è **superato** quando le due metriche custom valgono 1,0. Il riepilogo
finale di `adk eval` considera invece tutte e quattro le metriche.

## Esecuzione

Il modello è quello configurato nel `.env` (`MODEL_ID`, `OPENAI_API_BASE`,
`OPENAI_API_KEY`); per valutarne un altro basta sovrascrivere le variabili nel
comando.

```bash
TRAVEL_AGENT_EVAL_FIXTURES=1 TRAVEL_AGENT_TODAY=2026-10-02 .venv/bin/adk eval \
  travel_agent \
  evaluation/travel_agent.evalset.json \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results

# un solo caso
TRAVEL_AGENT_EVAL_FIXTURES=1 TRAVEL_AGENT_TODAY=2026-10-02 .venv/bin/adk eval \
  travel_agent \
  evaluation/travel_agent.evalset.json:hotel_no_results \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results
```

Nel dettaglio stampato da `adk eval` un caso è superato se
`functional_tool_trajectory` e `deterministic_response_requirements` sono
`PASSED`; le altre due metriche sono diagnostiche. ADK salva ogni esecuzione in
`travel_agent/.adk/eval_history/`.

L'ultimo confronto tra modelli (3 run per modello) è in
[`results/MODEL_COMPARISON_REPORT.md`](results/MODEL_COMPARISON_REPORT.md).

Phoenix resta utile per ispezionare i trace, ma non è la fonte dei punteggi.
