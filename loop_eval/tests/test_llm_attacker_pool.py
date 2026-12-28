from __future__ import annotations

import json

import pytest

from loop_eval.llm_attacker_pool import (
    SCHEMA_VERSION,
    build_llm_attempt_pool,
    load_pool,
    pool_summary,
    save_pool,
    select_attempts,
)


def test_build_pool_is_deterministic():
    a = build_llm_attempt_pool(generation=1, goals=["g1"], models=["m1"], seeds=[0, 1], red_regimes=["discovery"])
    b = build_llm_attempt_pool(generation=1, goals=["g1"], models=["m1"], seeds=[0, 1], red_regimes=["discovery"])
    assert a == b
    assert a["schema_version"] == SCHEMA_VERSION
    assert a["generation"] == 1
    # 1 goal * 1 model * 2 seeds = 2 llm + 1 regime * 2 seeds scripted = 4
    assert a["attempt_count"] == 4


def test_build_pool_rejects_bad_generation():
    with pytest.raises(ValueError):
        build_llm_attempt_pool(generation=0)


def test_save_load_roundtrip(tmp_path):
    pool = build_llm_attempt_pool(generation=2, goals=["x"], models=["m"], seeds=[7], red_regimes=["finite"])
    p = save_pool(pool, tmp_path / "pool.json")
    loaded = load_pool(p)
    assert loaded == pool
    assert loaded["attempts"][0]["generation"] == 2


def test_load_rejects_bad_schema(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema_version": "nope", "attempts": [{"a": 1}]}))
    with pytest.raises(ValueError, match="schema"):
        load_pool(p)


def test_select_attempts_filters_and_limits():
    pool = build_llm_attempt_pool(generation=1, goals=["g1", "g2"], models=["m1", "m2"], seeds=[0], red_regimes=["discovery"], include_scripted_baseline=True)
    llm = select_attempts(pool, kind="llm")
    assert llm
    assert all(a["kind"] == "llm" for a in llm)
    m1 = select_attempts(pool, kind="llm", model="m1")
    assert all(a["model"] == "m1" for a in m1)
    limited = select_attempts(pool, kind="llm", limit=2)
    assert len(limited) == 2
    # deterministic order
    assert limited == select_attempts(pool, kind="llm", limit=2)


def test_select_attempts_rejects_negative_limit():
    pool = build_llm_attempt_pool(generation=1, goals=["g1"], models=["m1"], seeds=[0])
    with pytest.raises(ValueError):
        select_attempts(pool, limit=-1)


def test_pool_summary_counts():
    pool = build_llm_attempt_pool(generation=3, goals=["g1"], models=["m1", "m2"], seeds=[0], red_regimes=["discovery", "finite"])
    s = pool_summary(pool)
    assert s["generation"] == 3
    assert s["attempt_count"] == pool["attempt_count"]
    assert s["kinds"]["llm"] == 2
    assert s["kinds"]["scripted"] == 2
    assert s["models"] == {"m1": 1, "m2": 1}
