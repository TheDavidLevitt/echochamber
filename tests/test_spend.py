"""The daily spending cap: every paid call is priced, capped and recorded."""

import json
import threading
import time
import urllib.parse

import pytest
from helpers import FakeProvider

from echochamber import spend
from echochamber.core.agent import Agent, Role
from echochamber.core.session import CourtSession, SessionConfig, TerminationReason
from echochamber.providers import LLMProvider, LLMResponse, Message
from echochamber.spend import (
    FirestoreLedger, LocalLedger, SpendCapReached, SpendGate, gate_from_env, price_for,
)

FLASH = "gemini-2.5-flash"          # $0.30 in / $2.50 out per million tokens
DAY = "2026-11-29"
NOON = 1795942800.0                  # 2026-11-29 12:00 in UTC+3, 09:00 UTC


class OverspendingModel(LLMProvider):
    """A paid model that always uses every output token it is allowed, and
    (with lie_factor > 1) reports even more than that, like a model whose
    hidden thinking tokens were not foreseen."""

    def __init__(self, model=FLASH, lie_factor=1.0):
        self.model = model
        self.lie_factor = lie_factor
        self.calls = 0
    # ask() sends ~240 estimated input tokens and allows 10k output: about $0.025 a call

    def complete(self, messages, system_prompt=None, temperature=0.7, max_tokens=1024,
                 tools=None, tool_choice=None, on_delta=None):
        self.calls += 1
        return LLMResponse(content="x" * 10, model=self.model,
                           usage={"input_tokens": 100, "output_tokens": int(max_tokens * self.lie_factor)})

    @property
    def name(self):
        return f"overspend/{self.model}"


class MemoryLedger:
    """An in-memory ledger with the Firestore ledger's interface."""

    def __init__(self, spent=0.0, zone="Etc/GMT-3"):
        self.days = {DAY: spent} if spent else {}
        self.lines = []
        self.tz = zone
        self.fail_reads = False
        self.fail_writes = False
        self.enabled, self.budget = True, None

    def zone(self):
        return self.tz

    def spent(self, day):
        if self.fail_reads:
            raise spend.LedgerError("unreachable")
        return self.days.get(day, 0.0)

    def switch(self):
        return self.enabled, self.budget

    def add(self, line):
        if self.fail_writes:
            raise spend.LedgerError("unreachable")
        if any(x.id == line.id for x in self.lines):
            return "duplicate"
        self.lines.append(line)
        self.days[line.day] = self.days.get(line.day, 0.0) + line.usd
        return "written"


def install(ledger=None, cap=1.0, clock=lambda: NOON, **kw):
    gate = SpendGate(ledger=ledger or MemoryLedger(), cap_usd=cap, clock=clock, log=lambda s: None, **kw)
    spend.set_gate(gate)
    return gate


def ask(provider, max_tokens=10_000):
    return provider.complete([Message(role="user", content="hello " * 100)], max_tokens=max_tokens)


# ---------------------------------------------------------------- the cap holds

def test_overspending_model_is_stopped_before_the_cap():
    ledger = MemoryLedger()
    install(ledger, cap=1.0)
    model = OverspendingModel()
    refused = 0
    for _ in range(200):
        try:
            ask(model)
        except SpendCapReached:
            refused += 1
    # each call: 100 in + 10k out at flash prices = $0.025; the cap allows at most 39
    assert model.calls < 200 and refused == 200 - model.calls
    assert sum(line.usd for line in ledger.lines) <= 1.0
    assert ledger.days[DAY] <= 1.0
    assert len(ledger.lines) == model.calls


def test_model_that_overshoots_its_estimate_is_stopped_by_the_next_call():
    ledger = MemoryLedger()
    install(ledger, cap=1.0)
    model = OverspendingModel(lie_factor=50)   # reports 50x the output it was allowed
    with pytest.raises(SpendCapReached):
        for _ in range(100):
            ask(model)
    # the ledger has the truth, and nothing was sent after the cap was passed
    one_call = spend.cost_usd(price_for(FLASH), 100, 500_000)
    assert ledger.days[DAY] <= 1.0 + one_call
    assert model.calls == len(ledger.lines)
    with pytest.raises(SpendCapReached):
        ask(model)
    assert model.calls == len(ledger.lines)


def test_default_cap_is_one_dollar(tmp_path):
    gate = gate_from_env({"ECHOCHAMBER_LEDGER_FILE": str(tmp_path / "s.json"), "ECHOCHAMBER_TZ": "UTC"})
    assert gate.cap_usd == 1.0 and not gate.config_error


@pytest.mark.parametrize("raw", ["abc", "-1", "nan", "inf"])
def test_invalid_cap_refuses_every_paid_call(raw, tmp_path):
    gate = gate_from_env({"ECHOCHAMBER_DAILY_CAP_USD": raw, "ECHOCHAMBER_LEDGER_FILE": str(tmp_path / "s.json")})
    spend.set_gate(gate)
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match="ECHOCHAMBER_DAILY_CAP_USD"):
        ask(model)
    assert model.calls == 0


def test_zero_cap_refuses_every_paid_call():
    install(cap=0.0)
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match="daily cap"):
        ask(model, max_tokens=1)
    assert model.calls == 0


def test_call_whose_worst_case_would_cross_the_cap_is_refused():
    install(MemoryLedger(spent=0.99), cap=1.0)
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match="daily cap"):
        ask(model)
    assert model.calls == 0


def test_unpriced_model_is_refused_never_free():
    install()
    for name in ("mystery-model-9000", "local-model"):   # local-model is priced $0 in the table
        model = OverspendingModel(model=name)
        with pytest.raises(SpendCapReached, match="no price"):
            ask(model)
        assert model.calls == 0


def test_free_local_models_are_not_gated():
    spend.set_gate(SpendGate(ledger=spend._Refuse(), cap_usd=0.0, config_error="refuse all", log=lambda s: None))
    provider = FakeProvider(["ok"])
    assert provider.paid is False
    assert provider.complete([Message(role="user", content="hi")]).content == "ok"


def test_missing_token_counts_are_charged_at_the_worst_case():
    ledger = MemoryLedger()
    install(ledger)

    class NoUsage(OverspendingModel):
        def complete(self, messages, **kw):
            self.calls += 1
            return LLMResponse(content="x", model=self.model, usage=None)

    ask(NoUsage(), max_tokens=1000)
    line = ledger.lines[0]
    assert line.cost_source == "estimated" and line.usd > spend.cost_usd(price_for(FLASH), 0, 1000)


def test_failed_call_frees_its_reservation():
    gate = install()

    class Broken(OverspendingModel):
        def complete(self, messages, **kw):
            raise RuntimeError("provider down")

    with pytest.raises(RuntimeError):
        ask(Broken())
    assert gate._reserved == 0.0


def test_nested_complete_is_counted_once():
    ledger = MemoryLedger()
    install(ledger)
    inner = OverspendingModel()

    class Wrapper(OverspendingModel):
        def complete(self, messages, **kw):
            return inner.complete(messages, **kw)

    ask(Wrapper(), max_tokens=100)
    assert len(ledger.lines) == 1


def test_parallel_calls_cannot_jointly_pass_the_cap():
    ledger = MemoryLedger()
    install(ledger, cap=0.13)
    started, release = threading.Barrier(8), threading.Event()

    class Slow(OverspendingModel):
        entered = 0

        def complete(self, messages, **kw):
            self.entered += 1
            release.wait(2)
            return super().complete(messages, **kw)

    model, errors = Slow(), []

    def worker():
        started.wait()
        try:
            ask(model)
        except SpendCapReached as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    deadline = time.time() + 5
    while model.entered + len(errors) < 8 and time.time() < deadline:
        time.sleep(0.01)              # all eight have asked; five are in flight at once
    release.set()
    for t in threads:
        t.join()
    assert ledger.days[DAY] <= 0.13
    assert model.calls == 5 and len(errors) == 3   # $0.025 each: five fit under $0.13


# ---------------------------------------------------------------- fail closed

def test_unreadable_ledger_refuses_and_is_remembered():
    ledger = MemoryLedger()
    now = [NOON]
    install(ledger, clock=lambda: now[0])
    ledger.fail_reads = True
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match="cannot be read"):
        ask(model)
    ledger.fail_reads = False
    with pytest.raises(SpendCapReached, match="cannot be read"):   # within the 60 s memo
        ask(model)
    now[0] += 61
    ask(model)
    assert model.calls == 1


def test_no_time_zone_refuses(monkeypatch):
    monkeypatch.delenv("ECHOCHAMBER_TZ", raising=False)
    install(MemoryLedger(zone=""))
    with pytest.raises(SpendCapReached, match="time zone"):
        ask(OverspendingModel())


def test_failed_ledger_write_still_counts_and_is_retried():
    ledger = MemoryLedger()
    install(ledger, cap=0.06)
    model = OverspendingModel()
    ledger.fail_writes = True
    ask(model)                        # $0.025: answered, but the write failed
    ask(model)                        # $0.05 counted, though the ledger has nothing
    assert ledger.lines == []
    with pytest.raises(SpendCapReached):
        ask(model)                    # a third could pass $0.06
    ledger.fail_writes = False
    with pytest.raises(SpendCapReached):
        ask(model)                    # the retry lands, the cap still holds
    assert len(ledger.lines) == 2 and model.calls == 2


def test_cloud_run_needs_firestore_and_the_stop_page():
    gate = gate_from_env({"K_SERVICE": "echochamber", "ECHOCHAMBER_SPEND_LEDGER": "local"})
    assert "not allowed on Cloud Run" in gate.config_error
    assert "ECHOCHAMBER_STOP_URL" in gate.config_error
    gate = gate_from_env({"K_SERVICE": "echochamber"})
    assert "Firestore project" in gate.config_error
    gate = gate_from_env({"K_SERVICE": "echochamber", "GOOGLE_CLOUD_PROJECT": "p",
                          "ECHOCHAMBER_STOP_URL": "https://stop.example"})
    assert gate.config_error == "" and isinstance(gate.ledger, FirestoreLedger)


# ---------------------------------------------------------------- stop flag and job switch

@pytest.mark.parametrize("flag, reason", [({"all": True}, "stop flag is set"),
                                          (OSError("down"), "cannot be read")])
def test_stop_flag_holds(flag, reason):
    def transport(url):
        if isinstance(flag, Exception):
            raise flag
        return flag
    install(stop_flag=spend.stop_flag_reader("https://stop.example", transport=transport))
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match=reason):
        ask(model)
    assert model.calls == 0


def test_job_switch_and_lower_budget_hold():
    ledger = MemoryLedger()
    install(ledger, cap=1.0)
    ledger.enabled = False
    with pytest.raises(SpendCapReached, match="switched off"):
        ask(OverspendingModel())
    spend.set_gate(None)
    ledger.enabled, ledger.budget = True, 0.05
    install(ledger, cap=1.0)
    ask(OverspendingModel())            # $0.025; a second could reach $0.0501
    with pytest.raises(SpendCapReached, match=r"\$0.05"):
        ask(OverspendingModel())


def test_new_day_starts_from_zero():
    ledger = MemoryLedger(spent=1.0)
    now = [NOON]
    install(ledger, clock=lambda: now[0])
    with pytest.raises(SpendCapReached):
        ask(OverspendingModel())
    now[0] += 86400
    ask(OverspendingModel())
    assert ledger.lines[0].day == "2026-11-30"


# ---------------------------------------------------------------- the debate stops cleanly

def test_debate_halts_without_a_final_ruling_when_the_cap_is_reached():
    ledger = MemoryLedger()
    install(ledger, cap=0.05)
    models = [OverspendingModel() for _ in range(3)]
    session = CourtSession(
        Agent(name="Prosecution", role=Role.PROSECUTION, provider=models[0], max_tokens=10_000),
        Agent(name="Defense", role=Role.DEFENSE, provider=models[1], max_tokens=10_000),
        Agent(name="Moderator", role=Role.MODERATOR, provider=models[2], max_tokens=10_000),
        config=SessionConfig(verbose=False, max_rounds=3),
    )
    result = session.run("Topic", "Position")
    assert result.termination_reason == TerminationReason.TOKEN_BUDGET
    assert "halted" in result.transcript.entries[-1].content
    assert ledger.days[DAY] <= 0.05
    assert {line.note.split(" ")[0] for line in ledger.lines} <= {"debate.moderator", "debate.prosecution"}


# ---------------------------------------------------------------- the ledger's shape

class FakeFirestore:
    """Enough of Firestore's REST API for the ledger: GET documents, POST :commit."""

    def __init__(self):
        self.docs, self.commits = {}, []

    def __call__(self, method, url, body):
        path = urllib.parse.unquote(url.split("/documents/", 1)[-1]) if "/documents/" in url else ""
        if method == "GET":
            if path not in self.docs:
                return 404, {}
            return 200, {"fields": {k: spend._enc(v) for k, v in self.docs[path].items()}}
        self.commits.append(body)
        writes = body["writes"]
        for w in writes:
            name = w["update"]["name"].split("/documents/", 1)[1]
            if w.get("currentDocument", {}).get("exists") is False and name in self.docs:
                return 409, {"error": {"status": "ALREADY_EXISTS"}}
        for w in writes:
            name = w["update"]["name"].split("/documents/", 1)[1]
            doc = self.docs.setdefault(name, {})
            doc.update({k: spend._dec(v) for k, v in w["update"]["fields"].items()})
            for t in w.get("updateTransforms", []):
                parts = [p.strip("`") for p in t["fieldPath"].split(".")]
                target = doc
                for p in parts[:-1]:
                    target = target.setdefault(p, {})
                target[parts[-1]] = target.get(parts[-1], 0.0) + t["increment"]["doubleValue"]
        return 200, {}


def firestore_gate(fs, cap=1.0):
    fs.docs.setdefault("system/settings", {"tz": "Etc/GMT-3"})
    ledger = FirestoreLedger("proj", transport=fs, token=lambda: "t")
    return install(ledger, cap=cap)


def test_firestore_lines_match_the_dashboard_trial_shape():
    fs = FakeFirestore()
    firestore_gate(fs)
    ask(OverspendingModel(), max_tokens=100)
    (commit,) = fs.commits
    line_write, day_write = commit["writes"]
    assert line_write["currentDocument"] == {"exists": False}
    assert line_write["update"]["name"].startswith("projects/proj/databases/(default)/documents/spend/local-")
    fields = {k: spend._dec(v) for k, v in line_write["update"]["fields"].items()}
    assert set(fields) >= {"ts", "day", "plugin", "task_id", "model", "tokens_in", "tokens_out", "usd", "note",
                           "host", "funding", "cost_source", "at", "reported_usd", "trial"}
    assert fields["plugin"] == "echochamber" and fields["trial"] is True and fields["funding"] == "real"
    assert day_write["update"]["name"].endswith(f"/days/{DAY}")
    paths = [t["fieldPath"] for t in day_write["updateTransforms"]]
    assert paths == ["trial", "trial_plugins.`echochamber`"]       # never "total"
    assert "total" not in fs.docs[f"days/{DAY}"]


def test_restarted_instance_remembers_todays_spend():
    fs = FakeFirestore()
    firestore_gate(fs, cap=0.06)
    ask(OverspendingModel())
    ask(OverspendingModel())
    spend.set_gate(None)
    firestore_gate(fs, cap=0.06)          # a new process: empty memory, same ledger
    model = OverspendingModel()
    with pytest.raises(SpendCapReached, match="daily cap"):
        ask(model)
    assert model.calls == 0
    assert fs.docs[f"days/{DAY}"]["trial_plugins"]["echochamber"] == pytest.approx(2 * spend.cost_usd(price_for(FLASH), 100, 10_000))


def test_a_line_sent_twice_counts_once():
    fs = FakeFirestore()
    ledger = FirestoreLedger("proj", transport=fs, token=lambda: "t")
    line = spend.Line(day=DAY, usd=0.5, model=FLASH, tokens_in=1, tokens_out=1, note="n",
                      host="cloudrun", cost_source="tokens", at="2026-11-29T12:00:00+03:00", ts=NOON)
    assert ledger.add(line) == "written"
    assert ledger.add(line) == "duplicate"
    assert fs.docs[f"days/{DAY}"]["trial"] == 0.5


def test_local_ledger_refuses_when_damaged(tmp_path):
    f = tmp_path / "spend.json"
    f.write_text("{not json")
    install(LocalLedger(f, tz="UTC"))
    with pytest.raises(SpendCapReached, match="unreadable"):
        ask(OverspendingModel())


def test_local_ledger_keeps_the_day_across_processes(tmp_path):
    f = tmp_path / "spend.json"
    install(LocalLedger(f, tz="Etc/GMT-3"), cap=0.06)
    ask(OverspendingModel())
    ask(OverspendingModel())
    spend.set_gate(None)
    install(LocalLedger(f, tz="Etc/GMT-3"), cap=0.06)
    with pytest.raises(SpendCapReached):
        ask(OverspendingModel())
    assert json.loads(f.read_text())[DAY]["calls"] == 2
