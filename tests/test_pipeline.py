"""End-to-end: synthetic data -> analysis -> report, CLI and API."""
import json

import pytest
from fastapi.testclient import TestClient

from abtest.analyze import Config, analyze
from abtest.api import app
from abtest.cli import main
from abtest.data import generate_experiment
from abtest.report import build_report


@pytest.fixture(scope="module")
def demo():
    return generate_experiment(48_000, seed=2026)


def test_data_is_seeded_and_synthetic(demo):
    again = generate_experiment(48_000, seed=2026)
    assert demo.equals(again)
    assert set(demo["variant"]) == {"control", "treatment"}
    assert demo[["pre_revenue", "revenue"]].corr().iloc[0, 1] > 0.5  # CUPED covariate is informative


def test_analysis_detects_true_effect_and_heterogeneity(demo):
    res = analyze(demo)
    assert res["recommendation"]["decision"].startswith("SHIP")
    conv = res["metrics"][0]
    assert conv["significant"] and conv["bayes"]["prob_t_beats_c"] > 0.99
    rev = next(e for e in res["metrics"] if e["metric"] == "revenue")
    assert rev["cuped"]["variance_reduction"] > 0.3
    web = next(s for s in res["segments"] if s["level"] == "web")
    assert not web["significant_bh"]  # web has zero true lift in the generator


def test_srm_blocks_decision():
    res = analyze(generate_experiment(48_000, seed=2026, srm_drop=0.05))
    assert res["srm"]["mismatch"]
    assert res["recommendation"]["decision"].startswith("DO NOT DECIDE")


def test_report_files(demo, tmp_path):
    res = analyze(demo, Config(experiment_name="t", client="Cobalt Fictional Apps"))
    paths = build_report(res, str(tmp_path), name="r")
    md = open(paths["markdown"]).read()
    assert "Recommendation" in md and "SRM" in md and "Probability treatment beats control" in md
    html = open(paths["html"]).read()
    assert html.count("data:image/png;base64,") == 4
    assert json.load(open(paths["json"]))["recommendation"]["decision"] == res["recommendation"]["decision"]


def test_cli_generate_and_analyze(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    assert main(["generate", "--out", str(csv), "--n", "6000", "--seed", "1"]) == 0
    assert main(["analyze", "--data", str(csv), "--out-dir", str(tmp_path / "o"), "--correction", "bh"]) == 0
    assert (tmp_path / "o" / "report.html").exists()
    capsys.readouterr()
    main(["sample-size", "--baseline", "0.1", "--mde", "0.1"])
    assert json.loads(capsys.readouterr().out)["n_per_arm"] == 14751


def test_api_endpoints():
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/sample-size", json={"baseline": 0.1, "mde": 0.1}).json()["n_per_arm"] == 14751
    r = c.post("/test/proportions", json={"conversions_control": 480, "users_control": 5000,
                                          "conversions_treatment": 560, "users_treatment": 5000}).json()
    assert r["frequentist"]["p_value"] < 0.05 and r["bayesian"]["prob_t_beats_c"] > 0.95
    m = c.post("/test/means", json={"control": [1, 2, 3, 4, 5], "treatment": [2, 3, 4, 5, 7],
                                    "covariate_control": [1, 2, 2, 4, 5], "covariate_treatment": [2, 2, 4, 5, 6]}).json()
    assert {"welch", "mann_whitney", "cuped"} <= set(m)
    assert c.post("/srm", json={"counts": {"a": 1000, "b": 1300}}).json()["mismatch"] is True
    assert c.post("/correct", json={"p_values": [0.01, 0.04, 0.03], "method": "holm"}).json()["reject"] == [True, False, False]
    assert c.post("/test/proportions", json={"conversions_control": 10, "users_control": 5,
                                             "conversions_treatment": 1, "users_treatment": 5}).status_code == 422
    assert c.post("/sample-size", json={"kind": "means", "mde": 0.1}).status_code == 422
