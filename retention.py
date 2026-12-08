"""Replay a renewal decision using synthetic training data and reviewable evidence."""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from interventions import approved_interventions


@dataclass(frozen=True)
class Account:
    account: str
    active_seat_ratio: float
    usage_change: float
    open_tickets: int
    renewal_in_days: int

    def __post_init__(self):
        if not isinstance(self.account, str) or not self.account.strip():
            raise ValueError("account must be a nonempty label")
        for name in ("active_seat_ratio", "usage_change"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.active_seat_ratio <= 1 or self.usage_change < -1:
            raise ValueError("invalid seat ratio or fractional change in usage")
        for name in ("open_tickets", "renewal_in_days"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    def features(self):
        return [self.active_seat_ratio, self.usage_change, self.open_tickets]


def train_model(seed=17):
    """Fit a reproducible demonstration model against generated churn labels."""
    rng = np.random.default_rng(seed)
    seats = rng.uniform(0, 1, 5000)
    change = rng.uniform(-0.9, 0.6, 5000)
    tickets = rng.poisson(2.1, 5000)
    logits = 1.1 - 3.5 * seats - 3.1 * change + 0.35 * tickets
    labels = rng.random(len(seats)) < 1 / (1 + np.exp(-logits))
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(
        np.column_stack([seats, change, tickets]), labels
    )


CATALOG = {item["name"]: item for item in approved_interventions()}


def review(plan):
    issues = []
    keys = set(plan["evidence"])
    if not plan["actions"]:
        issues.append("An owner and a next action are required.")
    for action in plan["actions"]:
        if action["based_on"] not in keys or not action["owner"]:
            issues.append("An action is missing its evidence or owner.")
        if action["name"] == "commercial_offer_with_commitment" and plan["evidence"]["renewal_in_days"] > 120:
            issues.append("Commercial concessions are premature.")
    if plan["risk_band"] == "high" and not any(a["approval_required"] for a in plan["actions"]):
        issues.append("High-risk plans require an approval checkpoint.")
    return issues


def analyze(account, model):
    probability = float(model.predict_proba([account.features()])[0, 1])
    band = "high" if probability >= 0.70 else "medium" if probability >= 0.35 else "low"
    choices = []
    if account.open_tickets >= 3:
        choices.append(("support_escalation", "open_tickets"))
    if account.active_seat_ratio < 0.4:
        choices.append(("ai_deployment_squad", "active_seat_ratio"))
    elif account.usage_change < -0.15:
        choices.append(("workflow_adoption_workshop", "usage_change"))
    if band == "high" or (band == "medium" and account.renewal_in_days <= 60):
        choices.append(("executive_value_review", "risk_probability" if band == "high" else "renewal_in_days"))
    if not choices:
        choices.append(("monitor_next_usage_snapshot", "risk_probability"))
    catalog = {**CATALOG, "monitor_next_usage_snapshot": {
        "owner": "Customer Success", "summary": "Compare adoption at the next review.",
        "approval_required": False}}
    actions = [{"name": name, "based_on": field, "owner": catalog[name]["owner"],
                "summary": catalog[name]["summary"], "approval_required": catalog[name]["approval_required"]}
               for name, field in choices]
    evidence = asdict(account)
    evidence.pop("account")
    evidence["risk_probability"] = round(probability, 4)
    plan = {"account": account.account, "risk_band": band, "evidence": evidence, "actions": actions}
    plan["review_issues"] = review(plan)
    plan["status"] = ("needs_revision" if plan["review_issues"] else
                      "awaiting_approval" if any(a["approval_required"] for a in actions) else "ready")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON account snapshot")
    args = parser.parse_args()
    try:
        account = Account(**json.loads(args.input.read_text()))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(analyze(account, train_model()), indent=2))
