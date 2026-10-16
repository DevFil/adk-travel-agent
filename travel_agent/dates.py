"""Date in formato ISO condivise da prompt e tool.

Il modello converte da sé le espressioni dell'utente ("metà ottobre", "next
weekend") in date ISO: i tool non interpretano testo in linguaggio naturale.
"""

from datetime import date, datetime
from typing import Optional


def today_iso() -> str:
    """Data odierna per i prompt, es. '2026-10-06'."""
    return datetime.now().date().isoformat()


def parse_iso_date(value: object) -> Optional[date]:
    """Data ISO (YYYY-MM-DD) oppure None se il valore non è in quel formato."""
    try:
        return date.fromisoformat(str(value or "").strip())
    except ValueError:
        return None
