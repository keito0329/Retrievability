"""Unit tests for search-explainability analysis metrics."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.hits import compute_user_hit_row, _check_hit
from analysis.metrics import (
    compute_anchor_searchability_summary,
    compute_position_curve,
    compute_sehr,
    compute_title_overlap_by_search_subset,
    _safe_div,
)


# ---------------------------------------------------------------------------
# Toy fixtures
# ---------------------------------------------------------------------------

CACHE = {
    "A": ["B", "C", "D", "E", "F"],
    "B": ["A", "C", "D", "E", "F"],
    "C": ["A", "B", "D", "E", "F"],
}


def _make_hit_matrix(data: dict) -> pd.DataFrame:
    return pd.DataFrame(data).set_index("reviewer_id")


# ---------------------------------------------------------------------------
# _check_hit
# ---------------------------------------------------------------------------

class TestCheckHit:
    def test_hit_no_filter(self):
        assert _check_hit("B", ["A", "B", "C"], seen=set(), k=2, filter_seen=False) is True

    def test_miss_no_filter(self):
        assert _check_hit("Z", ["A", "B", "C"], seen=set(), k=3, filter_seen=False) is False

    def test_filter_seen_removes_from_candidates(self):
        # B is at rank 1 but it's in seen; C is at rank 2 → after filter, only C in top-1
        assert _check_hit("C", ["B", "C"], seen={"B"}, k=1, filter_seen=True) is True
        assert _check_hit("B", ["B", "C"], seen={"B"}, k=1, filter_seen=True) is False

    def test_empty_neighbors(self):
        assert _check_hit("A", [], seen=set(), k=5, filter_seen=False) is False

    def test_k_boundary(self):
        # target is at rank 5 exactly
        neighbors = ["A", "B", "C", "D", "TARGET"]
        assert _check_hit("TARGET", neighbors, seen=set(), k=5, filter_seen=False) is True
        assert _check_hit("TARGET", neighbors, seen=set(), k=4, filter_seen=False) is False


# ---------------------------------------------------------------------------
# compute_user_hit_row
# ---------------------------------------------------------------------------

class TestComputeUserHitRow:
    def test_basic_pos1_hit(self):
        # history = [A, B, C], target = D; anchor pos1 = C → neighbors of C = [A, B, D, E, F]
        row = compute_user_hit_row(
            reviewer_id="u1", target="D",
            history=["A", "B", "C"],
            cache=CACHE, ks=[5], positions=[1], filter_seen=False, top_m=10,
        )
        assert row["pos1_hit@5"] is True
        assert row["oracle_hit@5"] is True

    def test_pos1_miss_pos2_hit(self):
        # pos1=C → neighbors [A,B,D,E,F]; target=F → hit
        # pos2=B → neighbors [A,C,D,E,F]; target=F → hit
        row = compute_user_hit_row(
            reviewer_id="u2", target="F",
            history=["A", "B", "C"],
            cache=CACHE, ks=[5], positions=[1, 2], filter_seen=False, top_m=10,
        )
        assert row["pos1_hit@5"] is True
        assert row["pos2_hit@5"] is True

    def test_invalid_position(self):
        # history length 1 → pos2 is invalid
        row = compute_user_hit_row(
            reviewer_id="u3", target="B",
            history=["A"],
            cache=CACHE, ks=[5], positions=[1, 2], filter_seen=False, top_m=10,
        )
        assert row["pos1_hit@5"] is True
        assert row["pos2_hit@5"] is None  # MISSING
        assert row["valid_pos2"] is False

    def test_filter_seen(self):
        # history=[A, B, C], target=D
        # pos1 anchor=C, neighbors=[A,B,D,E,F]; after filtering seen {A,B,C}: [D,E,F]
        # target D at rank 1 after filtering → hit@1
        row = compute_user_hit_row(
            reviewer_id="u4", target="D",
            history=["A", "B", "C"],
            cache=CACHE, ks=[1], positions=[1], filter_seen=True, top_m=10,
        )
        assert row["pos1_hit@1"] is True

    def test_oracle(self):
        row = compute_user_hit_row(
            reviewer_id="u5", target="E",
            history=["A", "B", "C"],
            cache=CACHE, ks=[5], positions=[1, 2, 3], filter_seen=False, top_m=10,
        )
        assert row["oracle_hit@5"] is True
        assert row["historical_hit@5"] is True

    def test_historical_can_exceed_recent_positions(self):
        cache = {
            "old": ["TARGET", "X"],
            "last": ["Y", "Z"],
        }
        row = compute_user_hit_row(
            reviewer_id="u5b", target="TARGET",
            history=["old", "last"],
            cache=cache, ks=[1], positions=[1],
            filter_seen=False, top_m=10,
        )
        assert row["pos1_hit@1"] is False
        assert row["historical_hit@1"] is True

    def test_random_anchor(self):
        row = compute_user_hit_row(
            reviewer_id="u6", target="E",
            history=["A", "B", "C"],
            cache=CACHE, ks=[5], positions=[1], filter_seen=False, top_m=10,
            random_seeds=[42],
        )
        assert "random_hit@5_seed42" in row


# ---------------------------------------------------------------------------
# compute_sehr
# ---------------------------------------------------------------------------

class TestComputeSehr:
    def _model_hits(self, hits: dict) -> dict:
        return {rid: {"hit": h} for rid, h in hits.items()}

    def test_full_overlap(self):
        model = self._model_hits({"u1": True, "u2": True, "u3": False})
        hm = _make_hit_matrix({"reviewer_id": ["u1","u2","u3"], "pos1_hit@5": [True, True, False]})
        r = compute_sehr(model, hm, "pos1_hit@5", k=5)
        assert r["SEHR"] == pytest.approx(1.0)
        assert r["n_model_hit"] == 2

    def test_no_overlap(self):
        model = self._model_hits({"u1": True, "u2": False})
        hm = _make_hit_matrix({"reviewer_id": ["u1","u2"], "pos1_hit@5": [False, True]})
        r = compute_sehr(model, hm, "pos1_hit@5", k=5)
        assert r["SEHR"] == pytest.approx(0.0)
        assert r["model_only_rate"] == pytest.approx(1.0)

    def test_zero_denominator_returns_nan(self):
        import math
        model = self._model_hits({"u1": False, "u2": False})
        hm = _make_hit_matrix({"reviewer_id": ["u1","u2"], "pos1_hit@5": [True, False]})
        r = compute_sehr(model, hm, "pos1_hit@5", k=5)
        assert math.isnan(r["SEHR"])


# ---------------------------------------------------------------------------
# _safe_div
# ---------------------------------------------------------------------------

class TestSafeDiv:
    def test_normal(self):
        assert _safe_div(3.0, 4.0) == pytest.approx(0.75)

    def test_zero_denom(self):
        import math
        assert math.isnan(_safe_div(1.0, 0.0))


# ---------------------------------------------------------------------------
# compute_position_curve
# ---------------------------------------------------------------------------

class TestPositionCurve:
    def test_basic(self):
        hm = _make_hit_matrix({
            "reviewer_id": ["u1", "u2", "u3", "u4"],
            "pos1_hit@5":  [True, True, False, True],
            "valid_pos1":  [True, True, True,  True],
            "pos2_hit@5":  [False, True, False, None],
            "valid_pos2":  [True, True, True,  False],
            "oracle_hit@5":[True, True, False, True],
        })
        df = compute_position_curve(hm, positions=[1, 2], ks=[5], dataset="test", retriever="BM25")
        assert len(df) > 0
        pos1_row = df[(df["anchor_position"] == "pos1") & (df["K"] == 5)]
        assert float(pos1_row["search_rate"].values[0]) == pytest.approx(3 / 4)
        # pos2: valid_users = 3 (u4 is invalid), hits = 1 (u2)
        pos2_row = df[(df["anchor_position"] == "pos2") & (df["K"] == 5)]
        assert float(pos2_row["hits"].values[0]) == 1
        assert float(pos2_row["valid_users"].values[0]) == 3


class TestAnchorSearchabilitySummary:
    def test_hierarchy_rows(self):
        hm = _make_hit_matrix({
            "reviewer_id": ["u1", "u2"],
            "pos1_hit@5": [True, False],
            "valid_pos1": [True, True],
            "recent1_hit@5": [True, False],
            "historical_hit@5": [True, True],
            "valid_historical": [True, True],
        })
        df = compute_anchor_searchability_summary(
            hm, positions=[1], ks=[5], dataset="test", retriever="BM25"
        )
        hist = df[df["searchability_type"] == "Historical Searchability"]
        hard = df[df["anchor_scope"] == "not_all_history"]
        assert float(hist.iloc[0]["rate"]) == pytest.approx(1.0)
        assert float(hard.iloc[0]["rate"]) == pytest.approx(0.0)


class TestTitleOverlap:
    def test_title_overlap_by_subset(self):
        sequences = [
            {"reviewer_id": "u1", "target_asin": "T1", "history_asins": ["A1"]},
            {"reviewer_id": "u2", "target_asin": "T2", "history_asins": ["A2"]},
        ]
        hm = _make_hit_matrix({
            "reviewer_id": ["u1", "u2"],
            "pos1_hit@5": [True, False],
        })
        meta = pd.DataFrame([
            {"asin": "A1", "title": "Sigma angle brush", "category": "beauty"},
            {"asin": "T1", "title": "Sigma kabuki brush", "category": "beauty"},
            {"asin": "A2", "title": "tennis racket", "category": "sports"},
            {"asin": "T2", "title": "water bottle", "category": "sports"},
        ]).set_index("asin")
        df = compute_title_overlap_by_search_subset(
            sequences, hm, meta, "pos1_hit@5", dataset="test"
        )
        easy = df[df["search_subset"] == "easy"].iloc[0]
        assert easy["mean_shared_terms"] == pytest.approx(2.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
