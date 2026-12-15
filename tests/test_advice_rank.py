from rf_agent.trial_advice import rank_options


def cand(name, value, preds, parameter="w", cost=None):
    c = {"name": name, "parameter": parameter, "value_mm": value, "predictions": preds}
    if cost is not None:
        c["cost"] = cost
    return c


ALL3 = {"A": 1, "B": -1, "C": 0}   # 3 disagreeing pairs
TWO = {"A": 1, "B": 1, "C": -1}    # 2 disagreeing pairs
ONE = {"A": 1, "B": 0}             # 1 disagreeing pair


def names(result):
    return [r["name"] for r in result]


def test_ranks_by_disagreement_count_descending():
    cands = [cand("one", 0.3, ONE), cand("all3", 1.2, ALL3), cand("two", 2.0, TWO)]
    assert names(rank_options(cands, 10, set())) == ["all3", "two", "one"]


def test_score_divided_by_cost_default_one():
    cands = [cand("pricey", 1.0, ALL3, cost=3), cand("cheap", 1.1, TWO)]
    # pricey: 3/3 = 1.0, cheap: 2/1 = 2.0
    assert names(rank_options(cands, 10, set())) == ["cheap", "pricey"]


def test_stable_ties_keep_input_order():
    cands = [cand("x", 0.5, TWO), cand("y", 0.6, TWO, cost=1), cand("z", 0.7, ALL3)]
    assert names(rank_options(cands, 10, set())) == ["z", "x", "y"]


def test_skips_seen_pairs():
    cands = [cand("old", 1.2, ALL3), cand("new", 1.3, ONE), cand("other", 1.2, TWO, parameter="l")]
    out = names(rank_options(cands, 10, {("w", 1.2)}))
    assert out == ["other", "new"]


def test_skips_off_grid_values():
    cands = [cand("off", 1.25, ALL3), cand("on", 0.3, ONE), cand("on2", 2.7, TWO)]
    assert names(rank_options(cands, 10, set())) == ["on2", "on"]


def test_skips_over_budget():
    cands = [cand("big", 1.0, ALL3, cost=3), cand("fits", 1.1, TWO, cost=2)]
    assert names(rank_options(cands, 2, set())) == ["fits"]


def test_result_entries_are_dicts_with_name():
    out = rank_options([cand("a", 0.1, ONE)], 1, set())
    assert isinstance(out, list) and isinstance(out[0], dict) and out[0]["name"] == "a"


def test_empty_candidates():
    assert rank_options([], 5, set()) == []
