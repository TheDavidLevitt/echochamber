"""Daily spending cap and spend-ledger reporting for every paid model call.

Every provider's ``complete()`` passes through ``guarded_call`` (wired in
``providers/base.py``, so a new provider is covered without extra code). For a
paid provider it:

1. prices the call before sending it, from ``data/pricing.json``. A model with
   no price is refused: an unknown price never counts as free;
2. asks the gate. The gate refuses when the stop flag is set, when the job is
   switched off in the ledger, or when today's spend plus this call's
   worst case (estimated input + the full ``max_tokens`` output) would pass
   the daily cap;
3. sends the call, then records its real cost (from the provider's token
   counts; the worst-case estimate when the provider gives none).

Fail closed: if the cap setting is invalid, the ledger or the stop flag cannot
be read, or no time zone is known, paid calls are refused. Local LM Studio
models (``paid = False``) are never gated.

Ledger: a shared Firestore spend ledger, in its "trial" shape (the same
documents other programs on the same ledger write):
  spend/<id>   one line per call, written only if that id does not exist yet,
               so a retry never counts twice
  days/<day>   ``trial`` and ``trial_plugins.echochamber`` incremented in the
               same commit. Never ``total``: that field carries another
               program's enforced cap.
The cap reads ``days/<today>.trial_plugins.echochamber`` back, so a restarted
Cloud Run instance still knows what was spent today.

Settings (environment):
  ECHOCHAMBER_DAILY_CAP_USD   dollars per day, default 1.0
  ECHOCHAMBER_SPEND_LEDGER    "firestore" or "local"; default firestore on
                              Cloud Run, local elsewhere. Cloud Run refuses
                              "local" (a restart would forget the day's spend)
  ECHOCHAMBER_LEDGER_PROJECT  Firestore project; default GOOGLE_CLOUD_PROJECT
  ECHOCHAMBER_LEDGER_AUTH     "metadata" (Cloud Run default) or "gcloud"
  ECHOCHAMBER_LEDGER_FILE     local ledger file;
                              default ~/.local/state/echochamber/spend.json
  ECHOCHAMBER_TZ              day boundary if the ledger's system/settings has
                              no zone (local ledger: the machine's zone)
  ECHOCHAMBER_STOP_URL        the stop page's address; its /flag is read.
                              Required on Cloud Run; optional elsewhere
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from .core.usage import TokenBudgetExceeded

JOB = "echochamber"
DEFAULT_CAP_USD = 1.0
CACHE_S = 30.0          # how long a ledger read is trusted
NO_CACHE_ABOVE = 0.8    # above this share of the cap, read the ledger before every call
FAIL_MEMO_S = 60.0      # a failed read is remembered this long (the call is refused meanwhile)
READ_TIMEOUT_S = 8.0
CHARS_PER_TOKEN = 3.0   # deliberately low (real text is ~4): over-estimate, never under
TOKENS_PER_MESSAGE = 20


class SpendCapReached(TokenBudgetExceeded):
    """A paid call was refused. Subclasses TokenBudgetExceeded so a debate
    stops cleanly and skips the (token-spending) final ruling and fallbacks."""

    def __init__(self, reason: str):
        RuntimeError.__init__(self, f"spending held: {reason}")
        self.reason = reason
        self.spent = 0
        self.limit = 0


# ---------------------------------------------------------------- pricing

def price_for(model: str) -> Optional[tuple[float, float]]:
    """(input, output) dollars per million tokens, or None when unknown.

    Unlike ``costs.get_model_pricing`` this never falls back to free: the
    longest table key contained in the model name wins, and a zero output
    price counts as unknown.
    """
    from .core.costs import MODEL_PRICING
    m = (model or "").lower()
    if not m:
        return None
    best = None
    for key, p in MODEL_PRICING.items():
        k = key.lower()
        if k == m or k in m:
            if best is None or len(k) > len(best[0]):
                best = (k, p)
    if best is None or best[1].output_per_million <= 0:
        return None
    return best[1].input_per_million, best[1].output_per_million


def cost_usd(price: tuple[float, float], tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * price[0] + tokens_out * price[1]) / 1e6


def estimate_input_tokens(messages, system_prompt=None, tools=None) -> int:
    chars = len(system_prompt or "")
    for msg in messages or []:
        chars += len(getattr(msg, "content", "") or "")
        for tc in getattr(msg, "tool_calls", None) or []:
            chars += len(json.dumps(getattr(tc, "arguments", {}) or {}, default=str))
    for t in tools or []:
        chars += len(getattr(t, "name", "")) + len(getattr(t, "description", ""))
        chars += len(json.dumps(getattr(t, "parameters", {}) or {}, default=str))
    return int(math.ceil(chars / CHARS_PER_TOKEN)) + TOKENS_PER_MESSAGE * (len(messages or []) + 1)


# ---------------------------------------------------------------- ledgers

@dataclass
class Line:
    """One call, in the shared ledger's spend-line shape."""
    day: str
    usd: float
    model: str
    tokens_in: int
    tokens_out: int
    note: str
    host: str
    cost_source: str          # "tokens" | "estimated"
    at: str
    ts: float
    id: str = ""

    def __post_init__(self):
        # Fixed once per call: a retry resends the same Line, so the same id, and Firestore refuses
        # it the second time. The nonce keeps two identical calls in the same instant apart.
        if not self.id:
            h = hashlib.sha256(json.dumps([self.at, self.host, JOB, self.model, self.tokens_in,
                                           self.tokens_out, self.usd, self.note,
                                           uuid.uuid4().hex]).encode()).hexdigest()[:12]
            stamp = "".join(c for c in self.at if c.isdigit())[:17]
            self.id = f"{self.host[:40]}-{stamp}-{JOB}-{h}"

    def doc(self) -> dict:
        return {
            "ts": self.ts, "day": self.day, "plugin": JOB, "task_id": "", "model": self.model,
            "tokens_in": int(self.tokens_in), "tokens_out": int(self.tokens_out),
            "usd": float(self.usd), "note": self.note[:300],
            "host": self.host, "funding": "real", "cost_source": self.cost_source, "at": self.at,
            "reported_usd": float(self.usd), "trial": True,
        }


class LedgerError(RuntimeError):
    pass


def _enc(v):
    if v is None: return {"nullValue": None}
    if isinstance(v, bool): return {"booleanValue": v}
    if isinstance(v, int): return {"integerValue": str(v)}
    if isinstance(v, float): return {"doubleValue": v}
    if isinstance(v, str): return {"stringValue": v}
    if isinstance(v, dict): return {"mapValue": {"fields": {k: _enc(x) for k, x in v.items()}}}
    raise TypeError(type(v))


def _dec(v):
    k, x = next(iter(v.items()))
    if k == "nullValue": return None
    if k == "integerValue": return int(x)
    if k == "doubleValue": return float(x)
    if k == "mapValue": return {a: _dec(b) for a, b in x.get("fields", {}).items()}
    if k == "arrayValue": return [_dec(i) for i in x.get("values", [])]
    return x


def _token_source(auth: str) -> Callable[[], str]:
    cache = {"t": "", "until": 0.0}

    def get():
        if time.time() < cache["until"]:
            return cache["t"]
        if auth == "metadata":
            req = urllib.request.Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"})
            d = json.loads(urllib.request.urlopen(req, timeout=READ_TIMEOUT_S).read())
            cache.update(t=d["access_token"], until=time.time() + min(d.get("expires_in", 600), 3000) - 120)
        else:
            out = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True,
                                 text=True, timeout=30, check=True).stdout.strip()
            cache.update(t=out, until=time.time() + 1800)
        return cache["t"]
    return get


class FirestoreLedger:
    """The shared Firestore spend ledger over plain REST (standard library only)."""

    def __init__(self, project: str, auth: str = "metadata", transport=None, token=None):
        self.root = f"projects/{project}/databases/(default)/documents"
        self.base = "https://firestore.googleapis.com/v1/"
        self._token = token or _token_source(auth)
        self._transport = transport or self._urllib

    def _urllib(self, method, url, body):
        req = urllib.request.Request(url, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": "Bearer " + self._token(),
                                              "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=READ_TIMEOUT_S) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}

    def _get(self, path) -> Optional[dict]:
        status, body = self._transport("GET", self.base + urllib.parse.quote(f"{self.root}/{path}"), None)
        if status == 404:
            return None
        if status != 200:
            raise LedgerError(f"firestore read {path}: HTTP {status}")
        return {k: _dec(v) for k, v in (body.get("fields") or {}).items()}

    def zone(self) -> str:
        return str((self._get("system/settings") or {}).get("tz") or "")

    def spent(self, day: str) -> float:
        d = self._get(f"days/{day}") or {}
        return float((d.get("trial_plugins") or {}).get(JOB) or 0.0)

    def switch(self) -> tuple[bool, Optional[float]]:
        """(enabled, budget_day) from plugins/echochamber; a missing document may run."""
        d = self._get(f"plugins/{JOB}")
        if d is None:
            return True, None
        b = d.get("budget_day")
        return d.get("enabled", True) is not False, (float(b) if isinstance(b, (int, float)) else None)

    def add(self, line: Line) -> str:
        """'written' or 'duplicate'; raises LedgerError on any other failure."""
        inc = {"doubleValue": float(line.usd)}
        writes = [
            {"update": {"name": f"{self.root}/spend/{line.id}",
                        "fields": {k: _enc(v) for k, v in line.doc().items()}},
             "currentDocument": {"exists": False}},
            {"update": {"name": f"{self.root}/days/{line.day}", "fields": {}},
             "updateMask": {"fieldPaths": []},
             "updateTransforms": [{"fieldPath": "trial", "increment": inc},
                                  {"fieldPath": f"trial_plugins.`{JOB}`", "increment": inc}]},
        ]
        status, body = self._transport("POST", self.base + urllib.parse.quote(self.root) + ":commit",
                                       {"writes": writes})
        if status == 200:
            return "written"
        err = (body or {}).get("error") or {}
        if status == 409 or err.get("status") == "ALREADY_EXISTS" or (
                err.get("status") == "FAILED_PRECONDITION" and "exist" in str(err.get("message", "")).lower()):
            return "duplicate"
        raise LedgerError(f"firestore commit: HTTP {status}")


class LocalLedger:
    """A JSON file of per-day totals, for runs on a machine without Firestore.

    An unreadable or damaged file raises, so the gate refuses (fail closed).
    """

    def __init__(self, path: Path, tz: str = ""):
        self.path = Path(path).expanduser()
        self.tz = tz
        self._lock = threading.Lock()

    def zone(self) -> str:
        return self.tz or "local"

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError) as e:
            raise LedgerError(f"local ledger unreadable ({type(e).__name__})") from None
        if not isinstance(data, dict):
            raise LedgerError("local ledger damaged")
        return data

    def spent(self, day: str) -> float:
        return float((self._read().get(day) or {}).get("usd") or 0.0)

    def switch(self):
        return True, None

    def add(self, line: Line) -> str:
        with self._lock:
            data = self._read()
            d = data.setdefault(line.day, {"usd": 0.0, "calls": 0, "ids": []})
            if line.id in d.get("ids", []):
                return "duplicate"
            d["usd"] = float(d.get("usd", 0.0)) + float(line.usd)
            d["calls"] = int(d.get("calls", 0)) + 1
            d["ids"] = (d.get("ids", []) + [line.id])[-500:]
            for old in sorted(data)[:-14]:      # keep two weeks
                data.pop(old, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.path)
            return "written"


def day_in(zone: str, when: float) -> str:
    """The calendar day of `when` in `zone` ("local" = this machine's zone)."""
    if zone == "local":
        return datetime.fromtimestamp(when).astimezone().strftime("%Y-%m-%d")
    from zoneinfo import ZoneInfo
    return datetime.fromtimestamp(when, ZoneInfo(zone)).strftime("%Y-%m-%d")


def valid_zone(zone: str) -> bool:
    if zone == "local":
        return True
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(zone)
        return bool(zone)
    except Exception:
        return False


# ---------------------------------------------------------------- stop flag

def stop_flag_reader(url: str, transport=None) -> Callable[[], str]:
    """A reader of the stop page's /flag: '' to run, or the reason to hold.

    The flag holds EchoChamber when "all" is set. A flag that cannot be read
    holds too (fail safe).
    """
    def fetch():
        if transport:
            return transport(url.rstrip("/") + "/flag")
        with urllib.request.urlopen(url.rstrip("/") + "/flag", timeout=READ_TIMEOUT_S) as r:
            return json.loads(r.read() or b"{}")

    def read() -> str:
        try:
            flag = fetch()
        except Exception as e:  # noqa: BLE001
            return f"stop flag cannot be read ({type(e).__name__})"
        return "stop flag is set" if flag.get("all") else ""
    return read


# ---------------------------------------------------------------- the gate

@dataclass
class Ticket:
    estimate: float
    day: str
    price: tuple[float, float]


@dataclass
class SpendGate:
    ledger: object
    cap_usd: float
    stop_flag: Optional[Callable[[], str]] = None
    host: str = "local"
    config_error: str = ""
    clock: Callable[[], float] = time.time
    log: Callable[[str], None] = lambda s: print(s, file=sys.stderr)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _zone: tuple = ("", -1e18)           # (zone, read at)
    _read: tuple = ("", 0.0, -1e18)      # (day, ledger total, read at)
    _switch: tuple = (True, None)
    _since_read: float = 0.0             # written by this process since the last read
    _pending: list = field(default_factory=list)   # lines whose write failed
    _reserved: float = 0.0               # worst cases of calls in flight
    _failed_at: float = -1e18
    _failed_why: str = ""
    _flag: tuple = ("", -1e18)

    # -- reads, cached
    def _today(self) -> str:
        now = self.clock()
        if now - self._zone[1] > FAIL_MEMO_S or not self._zone[0]:
            try:
                z = self.ledger.zone()
            except Exception as e:  # noqa: BLE001
                raise LedgerError(f"time zone cannot be read ({type(e).__name__})") from None
            if not valid_zone(z):
                z = os.environ.get("ECHOCHAMBER_TZ", "")
            if not valid_zone(z):
                raise LedgerError("no time zone known for the day boundary")
            self._zone = (z, now)
        return day_in(self._zone[0], now)

    def _effective_cap(self) -> float:
        budget = self._switch[1]
        return min(self.cap_usd, budget) if budget is not None else self.cap_usd

    def _spent(self, day: str) -> float:
        now = self.clock()
        rday, total, at = self._read
        local = total + self._since_read
        stale = (rday != day or now - at > CACHE_S
                 or local >= NO_CACHE_ABOVE * self._effective_cap())
        if stale:
            total = float(self.ledger.spent(day))
            self._switch = self.ledger.switch()
            self._read, self._since_read = (day, total, now), 0.0
        pending = sum(line.usd for line in self._pending if line.day == day)
        return self._read[1] + self._since_read + pending + self._reserved

    def _flag_reason(self) -> str:
        if not self.stop_flag:
            return ""
        now = self.clock()
        why, at = self._flag
        if now - at > (FAIL_MEMO_S if "cannot" in why else CACHE_S):
            why = self.stop_flag()
            self._flag = (why, now)
        return why

    def _flush(self):
        keep = []
        for line in self._pending:
            try:
                self.ledger.add(line)
                if line.day == self._read[0]:
                    self._since_read += line.usd
            except Exception:  # noqa: BLE001
                keep.append(line)
        self._pending = keep

    # -- the two calls guarded_call makes
    def before(self, model: str, estimate_in: int, max_tokens: int) -> Ticket:
        """Reserve this call's worst case, or raise SpendCapReached."""
        if self.config_error:
            self._hold(self.config_error)
        price = price_for(model)
        if price is None:
            self._hold(f"no price for model '{model}' in data/pricing.json")
        estimate = cost_usd(price, estimate_in, max_tokens)
        with self._lock:
            why = self._flag_reason()
            if why:
                self._hold(why)
            now = self.clock()
            if now - self._failed_at < FAIL_MEMO_S:
                self._hold(self._failed_why)
            try:
                if self._pending:
                    self._flush()
                day = self._today()
                spent = self._spent(day)
            except Exception as e:  # noqa: BLE001
                self._failed_at = now
                self._failed_why = f"ledger cannot be read: {e}"
                self._hold(self._failed_why)
            if self._switch[0] is False:
                self._hold(f"job '{JOB}' is switched off in the ledger")
            cap = self._effective_cap()
            if spent + estimate > cap + 1e-12:
                self._hold(f"daily cap ${cap:.2f} reached: ${spent:.4f} spent or in flight today, "
                           f"this call could cost up to ${estimate:.4f}")
            self._reserved += estimate
            return Ticket(estimate=estimate, day=day, price=price)

    def after(self, ticket: Ticket, model: str, usage: Optional[dict], note: str) -> Line:
        """Release the reservation and record what the call cost."""
        tin = int((usage or {}).get("input_tokens") or 0)
        tout = int((usage or {}).get("output_tokens") or 0)
        if usage and (tin or tout):
            usd, source = cost_usd(ticket.price, tin, tout), "tokens"
        else:
            usd, source = ticket.estimate, "estimated"   # no counts: charge the worst case
        now = self.clock()
        line = Line(day=ticket.day, usd=round(usd, 8), model=model, tokens_in=tin, tokens_out=tout,
                    note=note, host=self.host, cost_source=source,
                    at=datetime.fromtimestamp(now).astimezone().isoformat(timespec="microseconds"), ts=now)
        with self._lock:
            self._reserved = max(0.0, self._reserved - ticket.estimate)
            try:
                self.ledger.add(line)          # 'written' or 'duplicate': in the ledger either way
                if line.day == self._read[0]:
                    self._since_read += line.usd
            except Exception as e:  # noqa: BLE001
                self.log(f"spend ledger write failed (kept, counted, retried next call): {e}")
                self._pending.append(line)
        return line

    def release(self, ticket: Ticket):
        """The call failed before any answer: nothing to record."""
        with self._lock:
            self._reserved = max(0.0, self._reserved - ticket.estimate)

    def _hold(self, why: str):
        self.log(f"spend gate: held ({why})")
        raise SpendCapReached(why)


# ---------------------------------------------------------------- configuration

def _on_cloud_run() -> bool:
    return bool(os.environ.get("K_SERVICE"))


class _Refuse:
    """Stand-in ledger when the configuration is unusable."""
    def zone(self): raise LedgerError("not configured")
    def spent(self, day): raise LedgerError("not configured")
    def switch(self): return True, None
    def add(self, line): raise LedgerError("not configured")


def gate_from_env(env=None) -> SpendGate:
    env = os.environ if env is None else env
    cloud = bool(env.get("K_SERVICE"))
    errors = []

    raw = env.get("ECHOCHAMBER_DAILY_CAP_USD", "")
    cap = DEFAULT_CAP_USD
    if raw.strip():
        try:
            cap = float(raw)
            if not math.isfinite(cap) or cap < 0:
                raise ValueError
        except ValueError:
            errors.append(f"ECHOCHAMBER_DAILY_CAP_USD is not a dollar amount ({raw[:20]!r})")
            cap = 0.0

    kind = env.get("ECHOCHAMBER_SPEND_LEDGER", "firestore" if cloud else "local").strip().lower()
    ledger = _Refuse()
    if kind == "firestore":
        project = env.get("ECHOCHAMBER_LEDGER_PROJECT") or env.get("GOOGLE_CLOUD_PROJECT", "")
        if not project:
            errors.append("no Firestore project for the spend ledger (ECHOCHAMBER_LEDGER_PROJECT)")
        else:
            ledger = FirestoreLedger(project, env.get("ECHOCHAMBER_LEDGER_AUTH", "metadata" if cloud else "gcloud"))
    elif kind == "local":
        if cloud:
            errors.append("a local spend ledger is not allowed on Cloud Run (a restart would forget the day's spend)")
        else:
            ledger = LocalLedger(env.get("ECHOCHAMBER_LEDGER_FILE", "~/.local/state/echochamber/spend.json"),
                                 tz=env.get("ECHOCHAMBER_TZ", "") or "local")
    else:
        errors.append(f"ECHOCHAMBER_SPEND_LEDGER must be firestore or local, not {kind[:20]!r}")

    stop = None
    url = env.get("ECHOCHAMBER_STOP_URL", "").strip()
    if url:
        stop = stop_flag_reader(url)
    elif cloud:
        errors.append("ECHOCHAMBER_STOP_URL is not set (required on Cloud Run)")

    return SpendGate(ledger=ledger, cap_usd=cap, stop_flag=stop,
                     host="cloudrun" if cloud else "local", config_error="; ".join(errors))


_gate: Optional[SpendGate] = None
_gate_lock = threading.Lock()
_local = threading.local()


def get_gate() -> SpendGate:
    global _gate
    with _gate_lock:
        if _gate is None:
            _gate = gate_from_env()
        return _gate


def set_gate(gate: Optional[SpendGate]) -> None:
    """Replace the process's gate (tests); None rebuilds it from the environment."""
    global _gate
    with _gate_lock:
        _gate = gate


@contextmanager
def spend_note(note: str):
    """Label the calls made inside the block in the ledger (e.g. 'debate.defense')."""
    prev = getattr(_local, "note", "")
    _local.note = note
    try:
        yield
    finally:
        _local.note = prev


# ---------------------------------------------------------------- the one place calls pass

def guarded_call(provider, fn, args, kwargs):
    """Run provider.complete through the gate. Only the outermost call is gated,
    so a provider that calls another provider's complete() is not counted twice."""
    depth = getattr(_local, "depth", 0)
    if depth or getattr(provider, "paid", True) is False:
        return fn(provider, *args, **kwargs)

    from .providers.base import LLMProvider
    bound = inspect.signature(LLMProvider.complete).bind(provider, *args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    model = str(getattr(provider, "model", "") or "")
    gate = get_gate()
    ticket = gate.before(model, estimate_input_tokens(a["messages"], a["system_prompt"], a["tools"]),
                         int(a["max_tokens"] or 0))
    _local.depth = depth + 1
    try:
        response = fn(provider, *args, **kwargs)
    except BaseException:
        gate.release(ticket)
        raise
    finally:
        _local.depth = depth
    note = getattr(_local, "note", "") or ""
    gate.after(ticket, model, getattr(response, "usage", None),
               f"{note} via {provider.name}".strip() if note else str(provider.name))
    return response
