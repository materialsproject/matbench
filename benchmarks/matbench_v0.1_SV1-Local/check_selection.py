"""Verify the published aggregate decision tables. No private or raw data needed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify(root=ROOT):
    doc = json.loads((root / "checkpoint_selection.json").read_bytes())
    training = json.loads((root / "pretraining.json").read_bytes())
    assert doc["checkpoint"] == training["stages"][-1]["sha256"]
    assert doc["n_candidates"] == 55 and doc["crystals"] == 530 and doc["systems"] == 313
    assert set(doc["criteria"]) == {"original", "counterfactual", "rel_force", "edge_abs"}
    history = doc["criteria"]["original"]
    costs = {r["tag"]: r["timing"] for r in history["all"]}
    assert len(costs) == 55
    for name, criterion in doc["criteria"].items():
        rows = criterion["all"]
        assert {r["tag"]: r["timing"] for r in rows} == costs
        assert len(rows) == len(costs) and all(r["n"] == 530 for r in rows)
        empirical = min(rows, key=lambda x: x["mean"])
        assert criterion["minimum"] == empirical["tag"]
        assert empirical["lo"] == empirical["hi"] == 0
        pool = [r for r in rows if r["lo"] <= 0]
        winner = min(pool, key=lambda x: (x["timing"], x["mean"]))
        assert criterion["primary"] == winner["tag"]
        print(name, "point minimum", empirical["tag"], "selection", winner["tag"])
    assert history["primary"] == doc["historical_choice"] == "br_fp_sv1e40"
    return doc

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify()
