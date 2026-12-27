"""HTTP API and analyst console.

POST /v1/score      score one transaction, get approve / review / decline with reasons
POST /v1/feedback   report the outcome (chargeback or confirmed genuine)
GET  /v1/decisions  recent decisions, newest first
GET  /v1/stats      totals by action
GET  /v1/policy     current costs;  PUT /v1/policy to change them
GET  /v1/rules      hand-written rules and what they decided;  POST, PATCH, DELETE to manage them
POST /v1/rules/test what a rule would have done to past decisions
GET  /v1/explorer   held-out test scores for the console's cost explorer
POST /v1/demo/replay  stream held-out test traffic through /v1/score (demo only)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from fraudguard import __version__
from fraudguard.features import CATEGORIES, Txn
from fraudguard.policy import Costs
from fraudguard.rules import Conditions
from fraudguard.service import FraudService

log = logging.getLogger("fraudguard")
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("FRAUD_MODEL", ROOT / "models" / "default"))
DB_PATH = os.getenv("FRAUD_DB", "decisions.sqlite")
API_KEY = os.getenv("FRAUD_API_KEY", "")
DATA_CACHE = Path(os.getenv("FRAUD_DATA", ROOT / ".cache"))


class TxnIn(BaseModel):
    txn_id: str = Field(min_length=1, max_length=100)
    card: str = Field(min_length=4, max_length=64, description="card or account token, never the raw PAN")
    amount: float = Field(gt=0, lt=1_000_000)
    category: str = Field(description=", ".join(CATEGORIES))
    merchant: str = Field(min_length=1, max_length=200)
    ts: datetime | None = Field(default=None, description="defaults to now")


class FeedbackIn(BaseModel):
    txn_id: str
    fraud: bool


class CostsIn(BaseModel):
    chargeback_fee: float = Field(ge=0, le=1000)
    decline_fixed: float = Field(ge=0, le=1000)
    decline_margin: float = Field(ge=0, le=1)
    review_cost: float = Field(ge=0, le=1000)
    review_friction: float = Field(ge=0, le=1000)
    review_catch: float = Field(ge=0, le=1)
    review_capacity: int = Field(ge=0, le=1_000_000)


Text = Annotated[str, Field(min_length=1, max_length=200)]


class ConditionsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt condition must not widen the rule

    cards: list[Text] = Field(default=[], max_length=10_000)
    merchants: list[Text] = Field(default=[], max_length=10_000)
    categories: list[Literal[tuple(CATEGORIES)]] = []
    amount_over: float | None = Field(default=None, ge=0)
    amount_under: float | None = Field(default=None, gt=0)
    risk_over: float | None = Field(default=None, ge=0, le=1)
    risk_under: float | None = Field(default=None, ge=0, le=1)
    window: Literal["1h", "24h", "7d"] | None = None
    count_over: int | None = Field(default=None, ge=1)
    spend_over: float | None = Field(default=None, ge=0)


class RuleTestIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "review", "decline"]
    when: ConditionsIn = ConditionsIn()
    card_of: str | None = Field(default=None, description="txn_id of a past decision: adds that card to the rule")


class RuleIn(RuleTestIn):
    name: str = Field(min_length=1, max_length=100)
    expires_at: datetime | None = Field(default=None, description="UTC when no offset is given")


class RuleSwitch(BaseModel):
    enabled: bool


def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "missing or wrong X-API-Key")


def create_app(service: FraudService | None = None, warm: bool | None = None) -> FastAPI:
    state: dict = {"service": service, "replay": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["service"] is None:
            state["service"] = FraudService(MODEL_DIR, DB_PATH)
        if warm if warm is not None else os.getenv("FRAUD_WARM", "1") == "1":
            threading.Thread(target=_warm, args=(state["service"],), daemon=True).start()
        yield

    app = FastAPI(title="Fraud decisions", version=__version__, lifespan=lifespan)

    def svc() -> FraudService:
        return state["service"]

    @app.get("/v1/health")
    def health() -> dict:
        s = svc()
        return {
            "ok": True,
            "version": __version__,
            "cards_tracked": len(s.store.cards),
            "warm": getattr(s, "warmed", 0),
        }

    @app.post("/v1/score", dependencies=[Depends(require_key)])
    def score(t: TxnIn) -> dict:
        try:
            return svc().score(t.txn_id, Txn(t.card, t.ts or datetime.now(), t.amount, t.category, t.merchant))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/v1/feedback", dependencies=[Depends(require_key)])
    def feedback(f: FeedbackIn) -> dict:
        if not svc().feedback(f.txn_id, f.fraud):
            raise HTTPException(404, "no decision with that txn_id")
        return {"ok": True}

    @app.get("/v1/decisions")
    def decisions(limit: int = Query(50, ge=1, le=500), flagged: bool = False) -> list[dict]:
        return svc().recent(limit, ("review", "decline") if flagged else ("approve", "review", "decline"))

    @app.get("/v1/stats")
    def stats() -> dict:
        return {**svc().stats(), "replay": state["replay"]}

    @app.get("/v1/policy")
    def policy() -> dict:
        return svc().costs.to_dict()

    @app.put("/v1/policy", dependencies=[Depends(require_key)])
    def set_policy(c: CostsIn) -> dict:
        svc().set_costs(Costs(**c.model_dump()))
        return svc().costs.to_dict()

    def conditions(r: RuleTestIn) -> Conditions:
        given = r.when.model_dump()
        if r.card_of is not None:
            card = svc().card_of(r.card_of)
            if card is None:
                raise HTTPException(404, "no decision with that txn_id")
            given["cards"] = [*given["cards"], card]
        when = Conditions(**given)
        if problem := when.problem():
            raise HTTPException(422, problem)
        return when

    # Reading rules needs the key too: they tell a fraudster which limits to stay under.
    @app.get("/v1/rules", dependencies=[Depends(require_key)])
    def rules() -> list[dict]:
        return svc().list_rules()

    @app.post("/v1/rules", dependencies=[Depends(require_key)], status_code=201)
    def add_rule(r: RuleIn) -> dict:
        when, expires = conditions(r), r.expires_at
        if expires is not None:
            expires = expires if expires.tzinfo else expires.replace(tzinfo=timezone.utc)
            if expires <= datetime.now(timezone.utc):
                raise HTTPException(422, "expires_at is in the past")
        rule_id = svc().add_rule(r.name, r.action, when, expires)
        return next(x for x in svc().list_rules() if x["id"] == rule_id)

    @app.post("/v1/rules/test", dependencies=[Depends(require_key)])
    def test_rule(r: RuleTestIn) -> dict:
        return svc().test_rule(r.action, conditions(r))

    @app.patch("/v1/rules/{rule_id}", dependencies=[Depends(require_key)])
    def switch_rule(rule_id: int, s: RuleSwitch) -> dict:
        if not svc().enable_rule(rule_id, s.enabled):
            raise HTTPException(404, "no such rule")
        return {"ok": True}

    @app.delete("/v1/rules/{rule_id}", dependencies=[Depends(require_key)])
    def delete_rule(rule_id: int) -> dict:
        if not svc().delete_rule(rule_id):
            raise HTTPException(404, "no such rule")
        return {"ok": True}

    @app.get("/v1/explorer")
    def explorer() -> FileResponse:
        return FileResponse(MODEL_DIR / "explorer.json", media_type="application/json")

    @app.post("/v1/demo/replay", dependencies=[Depends(require_key)], status_code=202)
    def replay(n: int = Query(4000, ge=1, le=100_000), rate: float = Query(300, gt=0, le=5000)) -> dict:
        if state["replay"] and state["replay"]["running"]:
            raise HTTPException(409, "a replay is already running")
        state["replay"] = {"running": True, "sent": 0, "total": n}
        threading.Thread(target=_replay, args=(svc(), state, n, rate), daemon=True).start()
        return state["replay"]

    web = ROOT / "web"
    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


def _test_traffic():
    from fraudguard.data import load_transactions

    d = load_transactions(DATA_CACHE)
    return d


def _warm(service: FraudService) -> None:
    """Loads the validation period's history so test-period cards are not strangers."""
    try:
        d = _test_traffic()
        hist = d[d.split == "val"]
        service.warmed = service.warm(
            Txn(c, ts.to_pydatetime(), float(a), cat, m)
            for c, ts, a, cat, m in zip(hist.card, hist.ts, hist.amount, hist.category, hist.merchant, strict=True)
        )
    except Exception as e:  # no data download: the API still works, cards start without history
        log.warning("warm start skipped: %s", e)


def _replay(service: FraudService, state: dict, n: int, rate: float) -> None:
    try:
        d = _test_traffic()
        test = d[d.split == "test"]
        start = int(state.get("offset", 0))
        rows = test.iloc[start : start + n]
        state["offset"] = start + n
        for i, r in enumerate(rows.itertuples()):
            t0 = time.perf_counter()
            txn_id = f"demo-{r.Index}"
            service.score(txn_id, Txn(r.card, r.ts.to_pydatetime(), float(r.amount), r.category, r.merchant))
            service.feedback(txn_id, bool(r.label))  # in real life this arrives weeks later
            state["replay"]["sent"] = i + 1
            time.sleep(max(0.0, 1 / rate - (time.perf_counter() - t0)))
    except Exception as e:
        state["replay"]["error"] = str(e)
    finally:
        state["replay"]["running"] = False


app = create_app()
