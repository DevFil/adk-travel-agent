# Agente ADK Travel Agency con Qwen (Locale e Cloud)

Assistente per agenzia di viaggi intelligente realizzato con **Google Agent Development Kit (ADK)** e **Qwen 3.5**, eseguibile localmente tramite **Ollama** (con accelerazione GPU Vulkan o CPU) oppure collegato a un endpoint cloud compatibile (es. Alibaba Cloud DashScope).

L'agente principale (**Travel Coordinator**) accoglie l'utente, estrae in modo dinamico i vincoli del viaggio (partenza, destinazione, date, durata, budget, partecipanti, interessi), aggiorna in tempo reale lo **stato di sessione** (`TripState`) e orchestra le componenti specialistiche per suggerire mete e costruire itinerari su misura.

Per la documentazione architetturale completa e la roadmap del tirocinio, consultare [`docs/ARCHITETTURA_E_ROADMAP.md`](docs/ARCHITETTURA_E_ROADMAP.md).

---

## Requisiti

* **Sistema Operativo:** Linux (testato su Ubuntu 22.04 LTS) o macOS;
* **Python:** 3.10 o successivo;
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

Creare il file locale `.env` copiandolo dal template:

```bash
cp .env.example .env
```

Modificare il file `.env` selezionando la modalità desiderata (es. Ollama locale su porta `11435` o endpoint remoto).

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
├── requirements.txt              # Dipendenze Python (ADK, LiteLLM, Pydantic, HTTPX)
├── .env.example                  # Template configurazione ambiente
├── .env                          # Configurazioni locali e chiavi (ignorato da git)
├── demo.py                       # Runner interattivo da terminale con log di stato
├── docs/
│   ├── ARCHITETTURA_E_ROADMAP.md # Documentazione tecnica dettagliata e piano tesi
│   └── flowchart.md              # Diagramma di flusso Mermaid
└── travel_agent/                 # Package principale dell'agente ADK
    ├── __init__.py               # Espone root_agent per ADK Web e runner
    ├── model.py                  # Connettore LiteLLM con client no-thinking
    ├── state.py                  # Schema TripState e tool di gestione sessione
    ├── agent.py                  # Travel Coordinator (Root Agent)
    ├── tools/                    # Pure Tools (meteo, budget, POI, trasporti)
    └── subagents/                # Agenti specialistici (Destination Advisor, Itinerary Planner)
```

---

## 7. Risoluzione dei Problemi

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
