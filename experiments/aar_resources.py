"""Resource accounting shared by the controller, operator CLI, and reports."""

import math
from datetime import datetime, timezone

MODAL_PLANNER_HOURLY_USD = 0.09495
MODAL_SCORER_HOURLY_USD = 0.3172
PLANNER_TIMEOUT_S = 300
SCORER_TIMEOUT_S = 900

# Standard synchronous API prices in USD per million tokens.
CODEX_PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"
LONG_CONTEXT_THRESHOLD = 272_000
CODEX_PRICES = {
    "gpt-6-luna": {
        "short": (0.10, 0.01, 0.50),
        "long": (0.20, 0.02, 0.75),
    },
    "gpt-6.3-astra": {
        "short": (8.00, 0.40, 40.00),
        "long": (16.00, 0.80, 60.00),
    },
}
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens",
                "reasoning_output_tokens", "cache_write_input_tokens")
DEFAULT_BUDGET = {
    "total_usd": None,
    "adaption_training_usd_estimate": 1.5,
    "adaption_credit_usd_assumption": None,
    "adaption_operation_usd_reserve": 0.0,
    "modal_usd": 1.0,
    "codex_api_equivalent_usd": None,
    "codex_turn_reserve_usd": None,
    "adaption_credits": None,
    "adaption_operation_reserves": {},
    "adaption_training_starts": 2,
}


def amount(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_budget(settings=None):
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or settings.keys() - DEFAULT_BUDGET.keys():
        raise ValueError("Budget must be an object containing only supported resource limits")
    budget = {**DEFAULT_BUDGET, **settings}
    for key in ("modal_usd", "codex_api_equivalent_usd", "codex_turn_reserve_usd", "adaption_credits",
                "total_usd", "adaption_training_usd_estimate", "adaption_credit_usd_assumption",
                "adaption_operation_usd_reserve"):
        if budget[key] is not None and not amount(budget[key]):
            raise ValueError(f"{key} must be a finite nonnegative number or null")
    starts = budget["adaption_training_starts"]
    if type(starts) is not int or starts < 0:
        raise ValueError("adaption_training_starts must be a nonnegative integer")
    reserves = budget["adaption_operation_reserves"]
    if not isinstance(reserves, dict) or any(
        not isinstance(kind, str) or not kind or not amount(value) for kind, value in reserves.items()
    ):
        raise ValueError("adaption_operation_reserves must map operation names to nonnegative credits")
    if budget["codex_api_equivalent_usd"] and not budget["codex_turn_reserve_usd"]:
        raise ValueError("A positive Codex cap requires a positive per-turn reserve")
    if budget["adaption_credits"] and not {"raw_upload", "autoscientist"} <= reserves.keys():
        raise ValueError("An Adaption credit cap requires explicit reserves for raw_upload and autoscientist")
    return budget


def codex_cost(model, usage):
    if not usage or model not in CODEX_PRICES:
        return None
    fields = TOKEN_FIELDS[:3]
    if any(type(usage.get(key)) is not int or usage[key] < 0 for key in fields):
        return None
    inputs, cached, outputs = (usage[key] for key in fields)
    # The aggregate only reports the cache-write count, without the cache TTL.
    if cached > inputs or usage.get("cache_write_input_tokens", 0) != 0:
        return None
    rates = CODEX_PRICES[model]
    # With an aggregate above the threshold we cannot tell which individual requests crossed it.
    tier = "short" if inputs <= LONG_CONTEXT_THRESHOLD else "long"
    costs = {name: ((inputs - cached) * row[0] + cached * row[1] + outputs * row[2]) / 1_000_000
             for name, row in rates.items()}
    return {"usd": costs[tier], "lower_usd": costs["short"], "tier": tier,
            "rates_usd_per_million": dict(zip(("input", "cached_input", "output"), rates[tier])),
            "price_source": CODEX_PRICE_SOURCE}


def observe_balance(run, client, point):
    """Sample team balance without creating a dataset or treating its quote as a charge."""
    samples = run.setdefault("adaption_balance_samples", [])
    sample = {"id": len(samples) + 1, "point": point, "at": datetime.now(timezone.utc).isoformat(),
              "available_credits": None}
    try:
        quote = client.datasets.invent(estimate=True, domains=["medical"], rows=10)
        if quote.estimate is not True or quote.id is not None or not amount(quote.available_credits):
            raise ValueError("Expected an estimate-only balance response")
        sample["available_credits"] = quote.available_credits
    except Exception as error:
        sample["error"] = type(error).__name__
    samples.append(sample)
    return sample


def operation(run, key, kind, proposal):
    operations = run.setdefault("adaption_operations", {})
    return operations.setdefault(key, {
        "kind": kind, "proposal": proposal, "status": "submitting", "provider_id": None,
        "confirmed_credits": None,
        "reserve_credits": run.get("budget", DEFAULT_BUDGET)["adaption_operation_reserves"].get(kind),
    })


def resource_summary(run):
    turns = run.get("turns", [])
    costs = [turn.get("codex_api_equivalent") for turn in turns
             if turn.get("generation_started") is not False]
    unpriced = sum(cost is None for cost in costs)
    attempt = run.get("attempt_name")
    if (run.get("phase") == "planning" or attempt in run.get("modal_pending", {})) and not any(
        turn["attempt"] == attempt for turn in turns
    ):
        unpriced += 1
    ops = list(run.get("adaption_operations", {}).values())
    if "adaption_operations" not in run:
        # Older receipts retained provider IDs but had no operation ledger.
        for trial in run.get("trials", []) + run.get("cancelled_trials", []):
            for kind, field in (("raw_upload", "dataset_id"), ("autoscientist", "adaption_id")):
                if trial.get(field) and not any(op["provider_id"] == trial[field] for op in ops):
                    ops.append({"kind": kind, "provider_id": trial[field], "status": "historical",
                                "confirmed_credits": None, "reserve_credits": None})
    billable = [op for op in ops if op["status"] != "rejected"]
    samples = run.get("adaption_balance_samples", [])
    balances = [sample["available_credits"] for sample in samples if sample["available_credits"] is not None]
    summary = {
        "modal_usd_estimate": run["modal_estimate"],
        "modal_unmeasured_reserved_usd": sum(run.get("modal_unmeasured", {}).values()),
        "modal_pending_reserved_usd": sum(run.get("modal_pending", {}).values()),
        "codex_api_equivalent_usd_estimate": sum(cost["usd"] for cost in costs if cost is not None),
        "codex_api_equivalent_usd_lower": sum(cost["lower_usd"] for cost in costs if cost is not None),
        "codex_unpriced_turns": unpriced,
        "codex_tokens": {key: sum(turn.get("usage", {}).get(key, 0) for turn in turns) for key in TOKEN_FIELDS},
        "adaption_operations": len(ops),
        "adaption_training_starts": sum(op["kind"] == "autoscientist" for op in ops),
        "adaption_confirmed_credits": sum(op["confirmed_credits"] or 0 for op in billable),
        "adaption_unconfirmed_operations": sum(op["confirmed_credits"] is None for op in billable),
        "adaption_uncovered_operations": sum(op["confirmed_credits"] is None and op["reserve_credits"] is None
                                            for op in billable),
        "adaption_reserved_credits": sum(op["reserve_credits"] or 0 for op in billable
                                         if op["confirmed_credits"] is None),
        "adaption_balance_first": balances[0] if balances else None,
        "adaption_balance_latest": balances[-1] if balances else None,
        "adaption_balance_net_decrease": round(balances[0] - balances[-1], 9) if balances else None,
        "adaption_balance_peak_decrease": round(balances[0] - min(balances), 9) if balances else None,
    }
    budget = run.get("budget", DEFAULT_BUDGET)
    if budget.get("total_usd") is not None:
        estimate = budget["adaption_training_usd_estimate"]
        credit_usd = budget.get("adaption_credit_usd_assumption")
        observed = max(0, summary["adaption_balance_peak_decrease"] or 0) * credit_usd if credit_usd is not None else 0
        summary["adaption_observed_usd_assumption"] = observed
        summary["adaption_proxy_usd"] = max(observed, sum(op["kind"] == "autoscientist" for op in billable) * estimate)
        summary["total_usd_estimate"] = (summary["modal_usd_estimate"] + summary["codex_api_equivalent_usd_estimate"]
                                         + summary["adaption_proxy_usd"])
        summary["remaining_usd_estimate"] = budget["total_usd"] - summary["total_usd_estimate"]
    return summary


def budget_stop(run, *, modal_usd=0, codex_turn=False, adaption_kinds=()):
    budget = run.get("budget", DEFAULT_BUDGET)
    used = resource_summary(run)
    if budget.get("total_usd") is not None:
        if budget.get("adaption_credit_usd_assumption") is not None:
            samples = run.get("adaption_balance_samples", [])
            if not samples or samples[-1]["available_credits"] is None:
                return "Adaption balance is unavailable for the shared budget"
        if used["codex_unpriced_turns"]:
            return "Codex usage is unavailable for the shared budget"
        pending = used["modal_unmeasured_reserved_usd"] + used["modal_pending_reserved_usd"]
        reserve = (budget.get("codex_turn_reserve_usd") or 0) if codex_turn else 0
        reserve += adaption_kinds.count("autoscientist") * budget["adaption_training_usd_estimate"]
        reserve += len(adaption_kinds) * (budget.get("adaption_operation_usd_reserve") or 0)
        if used["total_usd_estimate"] + pending + modal_usd + reserve > budget["total_usd"]:
            return "Shared resource budget is insufficient for the next action"
    modal = budget["modal_usd"]
    if modal is not None and used["modal_usd_estimate"] + used["modal_unmeasured_reserved_usd"] + (
        used["modal_pending_reserved_usd"] + modal_usd
    ) > modal:
        return "Modal compute estimate plus reserves exceeds the session budget"
    codex = budget["codex_api_equivalent_usd"]
    if codex is not None:
        reserve = (budget["codex_turn_reserve_usd"] or 0) if codex_turn else 0
        spent = used["codex_api_equivalent_usd_estimate"]
        if spent >= codex or spent + reserve > codex:
            return "Codex API-equivalent budget reached or insufficient for another turn"
        if used["codex_unpriced_turns"]:
            return "Codex spend cannot be bounded after a turn without pricing or usage"
    cap = budget["adaption_credits"]
    if adaption_kinds:
        if used["adaption_training_starts"] + adaption_kinds.count("autoscientist") > budget["adaption_training_starts"]:
            return "Adaption training submission limit reached"
        if cap is not None:
            if cap == 0:
                return "Adaption credit budget is zero"
            reserves = budget["adaption_operation_reserves"]
            if any(kind not in reserves for kind in adaption_kinds) or used["adaption_uncovered_operations"]:
                return "Adaption operation has no credit reserve or confirmed charge"
            required = sum(reserves[kind] for kind in adaption_kinds)
            samples = run.get("adaption_balance_samples", [])
            if not samples or samples[-1]["available_credits"] is None:
                return "Adaption team balance could not be checked"
            accounted = max(used["adaption_confirmed_credits"] + used["adaption_reserved_credits"],
                            used["adaption_balance_peak_decrease"])
            if accounted >= cap or accounted + required > cap or required > samples[-1]["available_credits"]:
                return "Adaption credit budget or available team balance is insufficient"
    return None
