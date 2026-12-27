# Fraud decisions

Real-time card-fraud scoring that answers the question a payments team actually
has: approve, send to review, or decline. The answer depends on the money at stake,
not on one score cut-off.

![Live console](docs/console-live.jpg)

Most fraud models stop at a probability and a threshold, usually 0.5. That treats
a $4 coffee and a $900 laptop the same, and it ignores the analysts who can check
the doubtful middle. This service prices every option for every transaction:

- **approve**: if it is fraud, you pay the amount plus a chargeback fee,
- **decline**: if it is genuine, you lose the margin and annoy a customer,
- **review**: analyst time, limited by how many reviews the team can do a day,

and takes the cheapest. You set the costs; the console shows what they do to
the bottom line before you switch them on.

## Results

Public data: [Sparkov synthetic card transactions](https://huggingface.co/datasets/tripathyShaswata/ledgerfm-demo-sparkov)
(CC0, 1.85 million transactions, 999 cards, 2019 to 2020). The model trains on the
first 60 % of time, is calibrated on the next 20 %, and everything below is on the
last 20 % (129 days, 370,479 transactions, 1,349 frauds) that it never saw.

| Policy, same model | Total cost | Fraud value stopped | Genuine customers declined | Reviews a day |
| --- | --- | --- | --- | --- |
| No model, approve everything | $767,637 | 0 % | 0 | 0 |
| Decline when risk is over 50 % | $41,351 | 95.1 % | 54 | 0 |
| Best single threshold (tuned on validation) | $20,079 | 98.5 % | 212 | 0 |
| Expected cost, no review team | $20,149 | 98.8 % | 237 | 0 |
| **Expected cost with review (200 a day max)** | **$11,629** | **99.4 %** | **55** | **6.2** |

Costs: $25 chargeback fee, $8 plus 6 % of the amount per genuine decline, $4 per
review, 95 % of reviewed frauds caught. The best policy costs **72 % less than a 50 %
cut-off and 42 % less than the best tuned threshold**, and declines a quarter as
many real customers as the tuned threshold.

Two honest notes. Without a review team, pricing each decision does no better than a
well-tuned threshold here; the gain comes from adding the third option and spending
analyst time where the stake is highest. And Sparkov is synthetic and cleaner than
real traffic, so expect lower numbers on your own data. The method and the
comparison carry over; the exact figures will not.

**Behaviour matters more than the model.** The same gradient-boosted model, trained
on the raw fields only (amount, category, time), ranks frauds at 0.80 average
precision; with the card-behaviour features it reaches 0.97. Under the same policy,
raw fields cost $50,588 instead of $11,629.

Reproduce everything with `python -m fraudguard train` (downloads 24 MB, about a
minute on a laptop). Full results: [docs/benchmark.json](docs/benchmark.json).

## What it does

- **Behavioural features, computed the same way in training and live.** Per card:
  spend and count in the last hour, day and week, how far the amount is from the
  card's normal and from the category's normal, first time at this merchant, how
  often the card shops in this category and at this hour. One `FeatureStore` class
  replays history for training and serves the API, so there is no training/serving
  skew, and no feature can see the future or the label.
- **Calibrated probabilities.** Isotonic calibration on the validation period, so
  "30 % risk" means about 30 % (see the table in `docs/benchmark.json`). Cost-based
  decisions need that.
- **Reasons with every flag.** The top contributions behind each review or decline
  (TreeSHAP), in words an analyst or a customer-service agent can use: "Far above
  this card's usual amount", "First time at this merchant", "High spend in the last
  hour".
- **Review queue with capacity.** When more transactions are worth reviewing than the
  team can handle that day, the ones where a review saves the most get the slots.
- **Rules that take effect on the next payment.** Block a stolen card from the review
  queue, hold a merchant under attack, or cap payments per card per hour, without
  waiting for labels and a retrain. A rule can be tried on past decisions first, can
  end by itself, and shows how many frauds and genuine customers it has hit.
- **Safe to restart.** Card history, rules and the day's used review slots are rebuilt
  from the decision log, so a deploy does not blind the velocity features.
- **Safe to retry.** Scoring is idempotent on `txn_id`: a retried request gets the
  same answer and is not counted twice in the card's history.
- **Decision log.** Every decision, its expected costs and reasons are stored in
  SQLite; outcomes (chargebacks, confirmed genuine) are attached through
  `/v1/feedback`.

![Policy explorer](docs/console-policy.jpg)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m fraudguard serve          # http://127.0.0.1:8000
```

On start it downloads the public data once and replays the validation period
into the feature store, so cards have history. In the console, **Replay held-out
traffic** streams the test period through the same API with the true outcome
attached. **Policy** lets you change the costs and see the effect on four months
of held-out data before applying them.

```bash
curl -X POST localhost:8000/v1/score -H 'Content-Type: application/json' -d '{
  "txn_id": "a91f", "card": "tok_4000123412341234", "amount": 940.50,
  "category": "shopping_net", "merchant": "Kub-Heaney", "ts": "2020-08-26T02:11:00"}'
```

```json
{"txn_id": "a91f", "p": 0.8, "action": "decline",
 "expected_cost": {"approve": 772.4, "review": 42.82, "decline": 12.89},
 "reasons": [{"reason": "Far above the usual amount for this category", ...},
             {"reason": "Large amount", ...}, {"reason": "New card, no history yet", ...}]}
```

## API

| Method | Path | |
| --- | --- | --- |
| POST | `/v1/score` | `txn_id`, `card` (a token, never the raw card number), `amount`, `category`, `merchant`, `ts` |
| POST | `/v1/feedback` | `txn_id`, `fraud`: the outcome when it is known |
| GET | `/v1/decisions` | recent decisions; `?flagged=true` for reviews and declines |
| GET | `/v1/stats` | totals by action, known fraud, model info |
| GET / PUT | `/v1/policy` | the costs the decisions use |
| GET / POST | `/v1/rules` | list rules, add one |
| PATCH / DELETE | `/v1/rules/{id}` | `{"enabled": false}` to pause, delete to remove |
| POST | `/v1/rules/test` | what a rule would have done to the last 50,000 decisions |
| GET | `/v1/explorer` | held-out scores behind the policy explorer |

OpenAPI docs at `/docs`. Set `FRAUD_API_KEY` to require `X-API-Key` on writes and on
everything under `/v1/rules`.

### Rules

```bash
curl -X POST localhost:8000/v1/rules -H 'Content-Type: application/json' -d '{
  "name": "Card testing", "action": "decline", "expires_at": "2027-01-31T00:00:00Z",
  "when": {"amount_under": 5, "window": "1h", "count_over": 4}}'
```

Every condition in `when` has to hold: `cards`, `merchants`, `categories` (any of the
list), `amount_over`, `amount_under`, `risk_over`, `risk_under`, and with a `window` of
`1h`, `24h` or `7d`, `count_over` and `spend_over` per card, this payment included.
Send `"card_of": "<txn_id>"` instead of a card token to use the card of a past decision.

Approve rules win over decline rules, and decline over review. An approve rule overrides
the model as well, so keep those narrow. A review rule sends to review even when the
day's capacity is used up. Each decision returns the `rule` that made it and the
`model_action` the model would have taken. Testing a rule sees only the decision log, so
its hourly to weekly limits undercount for the first week of the log.

| Variable | Default | |
| --- | --- | --- |
| `FRAUD_MODEL` | `models/default` | model folder |
| `FRAUD_DB` | `decisions.sqlite` | decision log |
| `FRAUD_DATA` | `.cache` | where the public data is cached |
| `FRAUD_WARM` | `1` | replay history into the feature store on start |
| `FRAUD_API_KEY` | | require `X-API-Key` on writes and on rules |

## Using your own data

The feature store needs, per transaction: a card or account token, a time stamp,
the amount, a merchant category and a merchant id. Map your categories to the 14 in
`fraudguard/features.py` (or extend the list), replay your history through
`FeatureStore` in time order, and train with `fraudguard.model.train`. The
evaluation in `fraudguard/evaluate.py` shows the whole path, including the
time-ordered split: a random split leaks the future into training and makes
every fraud model look better than it is.

In production, keep the feature store in Redis or similar so several API workers
share it; the in-process store here keeps one worker's state.

## Layout

```
fraudguard/
  features.py   streaming per-card features (training and live)
  data.py       public data download, history replay
  model.py      LightGBM, isotonic calibration, reason codes
  policy.py     expected-cost decisions, review capacity, realised outcomes
  evaluate.py   time-ordered train / calibrate / test and the benchmark
  rules.py      hand-written rules, order of precedence, test on past decisions
  service.py    live scoring, idempotency, decision log, restart
  api.py        HTTP API and console
web/            console (no build step)
models/default  trained model, calibration, held-out scores for the explorer
```

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check . && ruff format --check .
```
