# Agente ADK Travel Agency con Qwen (Locale e Cloud)

Assistente per agenzia di viaggi intelligente realizzato con **Google Agent Development Kit (ADK)** e **Qwen 3.5**, eseguibile localmente tramite **Ollama** (con accelerazione GPU Vulkan o CPU) oppure collegato a un endpoint cloud compatibile (es. Alibaba Cloud DashScope).

L'agente principale (**Travel Coordinator**) accoglie l'utente, estrae in modo dinamico i vincoli del viaggio (partenza, destinazione, date, durata, budget, partecipanti, interessi), aggiorna in tempo reale lo **stato di sessione** (`TripState`) e orchestra le componenti specialistiche per suggerire mete e costruire itinerari su misura.

---

## Requisiti

* **Sistema Operativo:** Linux (testato su Ubuntu 22.04 LTS) o macOS;
* **Python:** 3.11 o successivo consigliato (3.10 funziona, ma è a fine supporto);
* **Ollama** (se si utilizza l'esecuzione locale) oppure un endpoint API compatibile OpenAI;
* Circa 3-4 GB di spazio su disco per il modello locale `qwen3.5:4b`.

Configurazioni hardware testate:
* **AMD Ryzen 7 PRO 7840U con Radeon 780M** (Ubuntu 22.04, Python 3.10, Ollama su Vulkan GPU);
* **Endpoint Cloud DashScope / Alibaba Cloud MaaS** (tramite API compatibile OpenAI).

---

## 1. Configurazione del Modello (Qwen)

È possibile eseguire l'agente scegliendo una delle seguenti modalità:

### Modalità A: GPU AMD integrata tramite Vulkan (Consigliata per Linux)
Abilita il backend Vulkan sperimentale e le GPU integrate (es. Radeon 780M), esponendo Ollama sulla porta `11435` per evitare conflitti con eventuali istanze Snap:

```bash
export OLLAMA_HOST="127.0.0.1:11435"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}"
export OLLAMA_VULKAN=1
export OLLAMA_IGPU_ENABLE=1
ollama serve
```

In un secondo terminale, verificare che il modello sia presente e funzionante:
```bash
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3.5:4b
OLLAMA_HOST=127.0.0.1:11435 ollama ps
```

Nel file `.env` impostare:
```dotenv
OPENAI_API_BASE=http://127.0.0.1:11435/v1
OPENAI_API_KEY=ollama
MODEL_ID=qwen3.5:4b
```

### Modalità B: Solo CPU
Per forzare l'esecuzione sulla CPU (porta `11436`):
```bash
export OLLAMA_HOST="127.0.0.1:11436"
export OLLAMA_LLM_LIBRARY=cpu
export GGML_VK_VISIBLE_DEVICES=-1
ollama serve
```

Nel file `.env` impostare:
```dotenv
OPENAI_API_BASE=http://127.0.0.1:11436/v1
OPENAI_API_KEY=ollama
MODEL_ID=qwen3.5:4b
```

### Modalità C: macOS (Apple Silicon)
Avviare l'app Ollama standard (porta `11434` con Metal attivo in automatico):
```bash
ollama pull qwen3.5:4b
```

Nel file `.env` impostare:
```dotenv
OPENAI_API_BASE=http://127.0.0.1:11434/v1
OPENAI_API_KEY=ollama
MODEL_ID=qwen3.5:4b
```

### Modalità D: Endpoint Cloud (es. Alibaba Cloud DashScope)
Se si desidera utilizzare un endpoint cloud compatibile OpenAI:
```dotenv
OPENAI_API_BASE=https://ws-xxxx.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=la_tua_api_key
MODEL_ID=qwen3.5:4b
```

---

## 2. Creare l'Ambiente Python

Dalla cartella principale del progetto:

```bash
# Creazione del virtual environment
python3 -m venv .venv

# Attivazione
source .venv/bin/activate

# Aggiornamento pip e installazione dipendenze
pip install --upgrade pip
pip install -r requirements.txt
```

> **Nota:** Riattivare sempre l'ambiente in ogni nuovo terminale con `source .venv/bin/activate`.

---

## 3. Configurare le Variabili d'Ambiente

Il progetto supporta due modalità di configurazione: l'utilizzo del file `.env` preconfigurato e cifrato (tramite [`dotenvx`](https://dotenvx.com)), oppure la configurazione manuale da template.

### Modalità A: Uso del file `.env` cifrato incluso

Il repository include già il file `.env` con le chiavi API e gli endpoint configurati, protetti da crittografia asimmetrica (`dotenvx`).

#### Decifrare il file `.env` in locale 
Esegui questo comando una tantum dalla cartella del progetto:
```bash
DOTENV_PRIVATE_KEY="<CHIAVE_PRIVATA_RICEVUTA>" npx -y @dotenvx/dotenvx decrypt
DOTENV_PRIVATE_KEY=753c19ab09ce4ef26cd17b115637c073b5592ac8c1fe9f562a918ee0f3e07883

```
Il file `.env` verrà ripristinato in chiaro sul tuo computer locale. Da questo momento in poi potrai lanciare l'applicazione direttamente con `python demo.py`.

---

## 4. Avviare l'Agente da Terminale

Con il modello attivo (locale o remoto), lanciare lo script interattivo:

```bash
source .venv/bin/activate
python demo.py
```

Durante la conversazione, lo script mostrerà:
1. Le chiamate ai tool eseguite dall'agente (es. `🔧 Tool Call: update_trip_details`).
2. Le risposte conversazionali in italiano.
3. Lo **stato JSON sincronizzato** della sessione dopo ogni turno.

Per mantenere separati i crediti delle ricerche esterne, configurare due chiavi
SearchApi.io distinte nel file `.env`:

```dotenv
SEARCHAPI_KEY=chiave_account_voli
SEARCHAPI_HOTELS_KEY=chiave_account_hotel
```

La seconda chiave alimenta il tool `search_hotels`. I risultati sono quotazioni
dinamiche per camera e soggiorno, non prenotazioni confermate.

### Esempi di prompt da provare:
```text
Vorrei fare un viaggio di 4 giorni a Barcellona a maggio con 600 euro partendo da Verona.
Saremo in 2 persone e ci piace l'arte, i musei e il buon cibo locale.
Mostrami il riepilogo del piano attuale.
In realtà non so dove andare, vorrei spendere poco ed andare al caldo a inizio ottobre.
```

---

## 5. Avviare Google ADK Web (Interfaccia Grafica)

Google ADK include un'interfaccia web per testare visivamente l'agente e monitorare le chiamate ai tool e ai sub-agenti:

```bash
source .venv/bin/activate
adk web \
  --host 127.0.0.1 \
  --port 8000 \
  --allow_origins '*' \
  --session_service_uri memory:// \
  --artifact_service_uri memory:// \
  --memory_service_uri memory:// \
  .
```

Aprire il browser all'indirizzo <http://127.0.0.1:8000> e selezionare **`travel_agent`**.

---

## 6. Struttura del Progetto

```text
travel-agency-agent/
├── README.md                     # Questa guida
├── requirements.txt              # Dipendenze Python (ADK, LiteLLM, Pydantic, HTTPX, Phoenix)
├── .env.example                  # Template configurazione ambiente
├── .env                          # Configurazioni e chiavi API cifrate con dotenvx
├── demo.py                       # Runner interattivo da terminale con log di stato
├── evaluation/                   # Evaluation ufficiale Google ADK
│   ├── travel_agent.evalset.json # Golden EvalSet (single e multi-turn)
│   ├── test_config.json          # Criteri e soglie ADK
│   └── metrics.py                # Controlli deterministici eseguiti da ADK
├── benchmark/                    # Harness Phoenix precedente (solo storico/trace)
├── docs/
│   ├── apiinfo.txt               # Documentazione API esterne
│   ├── BENCHMARKING_THESIS_GUIDE.md # Guida accademica e metodologica per la tesi
│   ├── google_flights_openapi_spec.yaml # Specifica OpenAPI Google Flights
│   └── prompt.txt                # Esempi e scenari di test
└── travel_agent/                 # Package principale dell'agente ADK
    ├── __init__.py               # Espone root_agent per ADK Web e runner
    ├── model.py                  # Connettore LiteLLM con client no-thinking
    ├── state.py                  # Schema TripState e tool di gestione sessione
    ├── agent.py                  # Travel Coordinator (Root Agent)
    ├── tools/                    # Pure Tools (meteo, budget, POI, voli, hotel)
    └── subagents/                # Agenti specialistici (Destination Advisor, Itinerary Planner)
```

---

## 7. Evaluation ufficiale Google ADK

La fonte ufficiale del benchmark è ora il framework nativo di Google ADK. Il
file `evaluation/travel_agent.evalset.json` contiene le conversazioni golden e
`evaluation/test_config.json` definisce i criteri. La suite non simula acquisti;
la ricerca completa chiama realmente i tool di voli e hotel usando quotazioni
deterministiche, così non consuma crediti dei provider esterni.

```bash
TRAVEL_AGENT_EVAL_FIXTURES=1 .venv/bin/adk eval \
  travel_agent \
  evaluation/travel_agent.evalset.json \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results
```

Per una demo rapida limitata al report finale:

```bash
.venv/bin/adk eval \
  travel_agent \
  evaluation/travel_agent.evalset.json:final_report_non_transactional \
  --config_file_path evaluation/test_config.json \
  --print_detailed_results
```

ADK valuta la traiettoria dei tool e la risposta rispetto alla golden response.
I risultati JSON, inclusi eventi e metadati di utilizzo, vengono salvati in
`travel_agent/.adk/eval_history/`; il generatore del progetto li aggrega nel
report comparativo. Phoenix rimane disponibile come strumento di osservabilità
dei trace, non come fonte dei punteggi del benchmark.

Dettagli e motivazioni metodologiche sono in [evaluation/README.md](evaluation/README.md).
Il confronto corrente è in [evaluation/results/MODEL_COMPARISON_REPORT.md](evaluation/results/MODEL_COMPARISON_REPORT.md).

---

## 8. Risoluzione dei Problemi

### `qwen3.5:latest does not support chat`
Questo accade se si interroga un server Ollama che ha scaricato solo la variante base non allineata a chat, oppure se la porta punta all'istanza Snap predefinita (`11434`). Assicurarsi di:
1. Usare il modello `qwen3.5:4b` (che include capacità di chat, function calling e vision).
2. Verificare che la porta in `.env` (`OPENAI_API_BASE`) corrisponda al server Ollama effettivamente attivo (es. `11435` per la GPU).

### `ImportError: cannot import name 'NotRequired' from 'typing'`
In Python 3.10 `NotRequired` appartiene a `typing_extensions`. Versioni molto recenti di LiteLLM (>= 1.90) possono presentare incompatibilità di importazione con Python 3.10. La versione stabile e verificata fissata in `requirements.txt` è `litellm==1.75.5.post2`.

### `Failed to create session` in ADK Web
Avviare `adk web` specificando `--allow_origins '*'` come indicato nel comando della Sezione 5.

### Il modello risponde molto lentamente (Thinking prolungato)
Nel file `travel_agent/model.py` è già implementato il client `NoThinkingClient`, che passa automaticamente `reasoning_effort="none"` a LiteLLM per disattivare catene di pensiero ridondanti e rispondere istantaneamente.

---

## 8. Scenari di Test e Prompt Consigliati

Per validare l'agente via terminale (`python demo.py`) o tramite interfaccia Web (`adk web`), è possibile utilizzare i seguenti scenari di test:

### Test 1: Flusso Completo (All-in-One)
*Testa la capacità del Coordinator di gestire slot-filling, ricerca voli e generazione itinerario in un singolo turno.*

> **Prompt:**  
> ```text
> Voglio andare a Barcellona per 4 giorni a metà ottobre in 2 persone, partendo da Verona. Abbiamo un budget di circa 500€ a persona e ci piacciono arte, architettura e buon cibo. Trovaci i voli e preparaci un itinerario giorno per giorno.
> ```
- **Cosa verificare:** Chiamata a `update_trip_details`, ricerca voli aggregata con `search_flights`, invocazione sincrona di `itinerary_planner` e sintesi finale al cliente.

---

### Test 2: Meta Aperta (Invocazione Destination Advisor)
*Testa lo scenario in cui l'utente non ha una meta definita e delega la scelta al consulente.*

> **Prompt:**  
> ```text
> Vorrei fare un weekend lungo (3 giorni) a novembre con partenza da Bologna o Milano. Cerco una meta europea con clima mite/soleggiato, budget 350€ a testa. Dove ci consigli di andare?
> ```
- **Cosa verificare:** Il Coordinator invoca immediatamente `destination_advisor`, che interroga il meteo storico/previsionale e consiglia 2-3 alternative compatibili col budget.

---

### Test 3: Memoria di Sessione e Slot-Filling Incrementale
*Testa la persistenza dello stato (`TripState`) attraverso più turni di conversazione.*

- **Turno 1 (Periodo e durata):**
  > ```text
  > Ciao, vorrei organizzare un viaggio di 5 giorni a inizio dicembre.
  > ```
  *(Il Coordinator accoglie la richiesta e chiede dettagli mancanti come partenza o budget).*

- **Turno 2 (Partenza, destinazione e passeggeri):**
  > ```text
  > Partiamo da Venezia, destinazione Vienna. Saremo in 2.
  > ```
  *(Aggiorna lo stato preservando durata e periodo indicati al Turno 1).*

- **Turno 3 (Interessi e richiesta itinerario):**
  > ```text
  > Ci interessano soprattutto i mercatini di Natale e la musica classica. Creaci l'itinerario.
  > ```
  *(Invoca `itinerary_planner` utilizzando tutti i dati accumulati nei turni precedenti).*

- **Turno 4 (Riepilogo finale):**
  > ```text
  > Fammi un riepilogo completo di tutto quello che abbiamo pianificato finora.
  > ```
  *(Invoca `view_trip_summary` e presenta lo stato complessivo della sessione).*

---

### Test 4: Ricerca Voli con Flessibilità Aeroporti
*Testa il raggruppamento intelligente degli aeroporti vicini per evitare chiamate API multiple a vuoto.*

> **Prompt:**  
> ```text
> Cercami i voli per Londra per il weekend del 23-26 ottobre partendo da Verona o aeroporti vicini.
> ```
- **Cosa verificare:** Esecuzione di **una sola chiamata API** aggregando gli aeroporti (es. `VRN,BGY,VCE`) e confronto dei prezzi a persona.

### Test 5: Ricerca Hotel sulla Meta Confermata

> **Prompt:**
> ```text
> Per Vienna cercami tre hotel per le date del viaggio, possibilmente con cancellazione gratuita.
> ```
- **Cosa verificare:** Il Coordinator mantiene Vienna come destinazione, invoca
  `search_hotels`, mostra check-in/check-out, prezzo per notte e totale soggiorno
  e non presenta le tariffe come prenotazioni confermate.
