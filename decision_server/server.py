"""Server FastAPI per i decision model (laya-multilingual, Decision-2.0 Kai e Sol).

Gira sul PC del lab e ascolta solo su 127.0.0.1: dal portatile si raggiunge con
un tunnel SSH (``ssh -N -L 8765:127.0.0.1:8765 gputesi``). I modelli si caricano
una volta all'avvio; ``DECISION_MODELS`` sceglie quali (default ``laya,kai,sol``,
circa 8 GB di VRAM). Nox-4B ne occupa 10 e va caricato da solo (``DECISION_MODELS=nox``).

``DECISION_REMOTE`` aggiunge modelli serviti da llama.cpp (``/v1/systemone``, stesse
domande e risposte), es. ``elephant=http://127.0.0.1:8999``: le richieste per quel
nome vengono inoltrate. Così elephant-1 (9B, solo GGUF) si usa come gli altri.

``DECISION_AUTOCAST_FP16=1`` esegue in fp16 l'autocast bf16 dei modelli Decision
2.0: serve sulle GPU senza il GEMM batched bf16 di cuBLAS (es. GTX TITAN X), dove
Sol e Nox altrimenti falliscono. Su Kai lo scarto misurato è al massimo 0,007.

Avvio sul lab::

    ~/jev-venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8765
"""
import os

os.environ.setdefault("USE_TF", "0")

import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, Optional, Union

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_IDS = {
    "laya": "convaiinnovations/laya-multilingual",
    "kai": "vllm-sr/Decision-2.0-Kai-0.6B",
    "sol": "vllm-sr/Decision-2.0-Sol-2B",
    "nox": "vllm-sr/Decision-2.0-Nox-4B",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if os.environ.get("DECISION_AUTOCAST_FP16", "").strip() in {"1", "true", "yes"}:
    _Autocast = torch.autocast

    class _Fp16Autocast(_Autocast):
        def __init__(self, device_type, dtype=None, *args, **kwargs):
            super().__init__(device_type, torch.float16 if dtype is torch.bfloat16 else dtype, *args, **kwargs)

    torch.autocast = _Fp16Autocast

# Per ogni modello: funzione (state, questions, max_len) -> risposta, più un lock
# perché il forward sullo stesso modello non va eseguito in parallelo.
_predictors: Dict[str, Callable[..., Dict[str, Any]]] = {}
_locks: Dict[str, threading.Lock] = {}


def _load_laya() -> Callable[..., Dict[str, Any]]:
    import laya

    agent = laya.load(MODEL_IDS["laya"], device=DEVICE)
    return lambda state, questions, max_len: agent.predict(state, questions, max_len=max_len)


def _load_decision2(name: str) -> Callable[..., Dict[str, Any]]:
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL_IDS[name], trust_remote_code=True).to(DEVICE).eval()
    return lambda state, questions, max_len: model.system_one(state=state, questions=questions)


def _load_remote(url: str) -> Callable[..., Dict[str, Any]]:
    import json
    import urllib.error
    import urllib.request

    endpoint = url.rstrip("/") + "/v1/systemone"

    def predict(state, questions, max_len):
        body = json.dumps({"state": state, "questions": questions}).encode()
        request = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise ValueError(error.read().decode(errors="replace")) from error

    return predict


def _plain(value: Any) -> Any:
    """Converte tensori/numpy annidati in tipi JSON nativi."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


@asynccontextmanager
async def lifespan(_: FastAPI):
    for name in filter(None, (n.strip() for n in os.environ.get("DECISION_MODELS", "laya,kai,sol").split(","))):
        _predictors[name] = _load_laya() if name == "laya" else _load_decision2(name)
        _locks[name] = threading.Lock()
    for entry in filter(None, (e.strip() for e in os.environ.get("DECISION_REMOTE", "").split(","))):
        name, url = entry.split("=", 1)
        MODEL_IDS[name] = url
        _predictors[name] = _load_remote(url)
        _locks[name] = threading.Lock()
    yield


app = FastAPI(title="Decision models", lifespan=lifespan)


class DecideRequest(BaseModel):
    model: str = "laya"
    state: Union[str, Dict[str, Any], list]
    questions: Dict[str, Dict[str, Any]]
    max_len: Optional[int] = None  # solo laya: fino a 8192 per testi lunghi


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "models": {name: MODEL_IDS[name] for name in _predictors},
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
    }


@app.post("/v1/decide")
def decide(req: DecideRequest) -> Dict[str, Any]:
    predict = _predictors.get(req.model)
    if predict is None:
        raise HTTPException(status_code=404, detail=f"modello '{req.model}' non caricato")
    started = time.perf_counter()
    with _locks[req.model]:
        try:
            result = predict(req.state, req.questions, req.max_len)
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model": MODEL_IDS[req.model],
        "answers": _plain(result.get("answers", {})),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
