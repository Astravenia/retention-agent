# Retention Agent

Given a subscription account snapshot, produce a renewal-risk estimate and a reviewable action plan. Each action names an owner, cites a signal and records whether a human needs to approve it.

## Replay a renewal

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python retention.py examples/renewal.json
python retention.py examples/recovered.json
python -m unittest -v
```

Both snapshots describe the same fictional account, 24 days before renewal. In the first, 28% of seats are active, usage fell 45%, and five tickets are open. The plan prioritizes support and requests approval for an executive review. In the second, usage has recovered and monitoring is sufficient.

## Decision path

1. A seeded logistic model estimates risk from adoption, change in usage and ticket count. Renewal timing affects the action policy separately.
2. A policy selects interventions from the catalog. Each decision carries the source field in `based_on`; inspect its value in `evidence`.
3. An independent review checks ownership, evidence references and the high-risk approval checkpoint. The program returns JSON. People carry out approved actions outside this application.

## Python API

```python
from retention import Account, analyze, train_model

model = train_model()
plan = analyze(Account("Demo-Orbit", 0.55, 0.0, 2, 24), model)
assert plan["status"] == "awaiting_approval"
```

## Evaluation and scope

The regression suite includes four reference decisions (high, low, and the same medium-risk snapshot on either side of the renewal window), a corrupted plan and malformed inputs. It checks policy behavior. Model probabilities come from a synthetic population; real-world calibration requires labeled outcomes. The default path runs locally without a model provider.

The intervention catalog and review rules build on John Data Lab's retention project. See LICENSE for its MIT notice.

## About Astravenia

This project is maintained in the [Astravenia GitHub organization](https://github.com/Astravenia). Learn more about Astravenia's AI education and open collaboration at [astravenia.com](https://astravenia.com/).
