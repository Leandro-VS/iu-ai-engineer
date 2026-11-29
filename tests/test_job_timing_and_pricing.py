import json
from datetime import datetime, timezone

from iu_ai_engineer.aws import pricing
from iu_ai_engineer.aws.job_timing import breakdown, format_seconds


def ts(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 28, 19, minute, second, tzinfo=timezone.utc)  # noqa: UP017


JOB = {
    "CreationTime": ts(30, 58),
    "TrainingEndTime": ts(37, 30),
    "BillableTimeInSeconds": 250,
    "TrainingTimeInSeconds": 250,
    "SecondaryStatusTransitions": [
        {"Status": "Starting", "StartTime": ts(30, 58), "EndTime": ts(33, 29)},
        {"Status": "Downloading", "StartTime": ts(33, 29), "EndTime": ts(36, 22)},
        {"Status": "Training", "StartTime": ts(36, 22), "EndTime": ts(37, 5)},
        {"Status": "Uploading", "StartTime": ts(37, 5), "EndTime": ts(37, 30)},
        {"Status": "Completed", "StartTime": ts(37, 30), "EndTime": ts(37, 30)},
    ],
}
TIMINGS = {
    "script_started_at": "2026-11-28T19:36:32.000000Z",
    "model_load_seconds": 5.0,
    "data_prep_seconds": 1.0,
    "train_seconds": 17.0,
    "post_training_seconds": 3.0,
}


def test_breakdown_without_script_timings():
    report = breakdown(JOB)
    assert report["total_seconds"] == 392
    assert [s["key"] for s in report["segments"]] == [
        "Starting",
        "Downloading",
        "Training",
        "Uploading",
    ]
    assert report["segments"][1]["seconds"] == 173


def test_breakdown_splits_training_phase_with_script_timings():
    report = breakdown(JOB, TIMINGS)
    by_key = {s["key"]: s["seconds"] for s in report["segments"]}
    assert by_key["container_setup"] == 10  # 19:36:22 -> 19:36:32
    assert by_key["train"] == 17
    assert by_key["other"] == 43 - (10 + 5 + 1 + 17 + 3)
    assert "Training" not in by_key
    assert report["train_seconds"] == 17 and report["billable_seconds"] == 250


def test_format_seconds():
    assert format_seconds(392) == "6m 32s"
    assert format_seconds(3725) == "1h 02m 05s"
    assert format_seconds(None) == "n/d"


def _product(instance, usage, component, usd):
    return json.dumps(
        {
            "product": {
                "attributes": {"instanceName": instance, "usagetype": usage, "component": component}
            },
            "terms": {
                "OnDemand": {"t": {"priceDimensions": {"d": {"pricePerUnit": {"USD": usd}}}}}
            },
        }
    )


def test_training_price_picks_training_on_demand():
    products = [
        _product("ml.g4dn.xlarge", "USE1-Host:ml.g4dn.xlarge", "Hosting", "0.7360000000"),
        _product("ml.g4dn.xlarge", "USE1-Train:ml.g4dn.xlarge", "Training", "0.7364000000"),
    ]
    assert pricing._training_price_from_products(products, "ml.g4dn.xlarge") == 0.7364


class BrokenSession:
    def client(self, *args, **kwargs):
        raise RuntimeError("sem permissão")


def test_training_price_falls_back_and_estimates_cost():
    price = pricing.training_price(BrokenSession(), "ml.g4dn.xlarge", "us-east-1")
    assert price.source == "fallback-aproximado"
    cost = pricing.estimate_cost(price, 250, 1)
    assert cost["usd"] == round(0.736 * 250 / 3600, 4)
    unknown = pricing.training_price(BrokenSession(), "ml.x.unknown", "us-east-1")
    assert unknown.source == "indisponível"
    assert pricing.estimate_cost(unknown, 250)["usd"] is None
