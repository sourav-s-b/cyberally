from environment.lab.ebpf import normalize_events, probe_environment, produce_from_lines
from environment.lab.fidelity import (compare_twin_lab, outcome_map,
                                      twin_outcome_rows)


def test_ebpf_probe_reports_blockers_and_fallback():
    blocked = probe_environment(
        which=lambda name: None,
        exists=lambda path: False,
        geteuid=lambda: 1000)
    assert blocked["available"] is False
    assert set(blocked["blockers"]) == {
        "not_root", "missing_btf_vmlinux", "missing_clang", "missing_bpftool"}
    assert blocked["fallback"] == "proxy_access"

    available = probe_environment(
        which=lambda name: f"/usr/bin/{name}",
        exists=lambda path: True,
        geteuid=lambda: 0)
    assert available["available"] is True
    assert available["blockers"] == []
    assert available["fallback"] is None


def test_ebpf_producer_falls_back_and_normalizes_fixture_events():
    lines = [
        '{"type":"connect","ts":1767000000,"pid":1,"dst":"10.0.0.10:3000"}',
        '{"type":"exec","ts":1767000001,"pid":2,"argv":["node"]}',
        '{"type":"open","ts":1767000002,"pid":2,"path":"/app/data"}',
    ]
    assert len(normalize_events(lines)) == 3
    blocked = produce_from_lines(
        lines, probe=lambda: {"available": False, "blockers": ["not_root"],
                              "fallback": "proxy_access"})
    assert blocked["ok"] is False
    assert blocked["records"] == []
    assert blocked["fallback"] == "proxy_access"
    ok = produce_from_lines(
        lines, probe=lambda: {"available": True, "blockers": [],
                              "fallback": None})
    assert ok["ok"] is True
    assert [r["event_type"] for r in ok["records"]] == [
        "ebpf_connect", "ebpf_exec", "ebpf_open"]


def test_twin_vs_lab_fidelity_comparison():
    twin_rows = [
        {"attack_id": "sqli-product-search", "success": True, "skipped": False},
        {"attack_id": "xss-product-review", "success": False, "skipped": False},
        {"attack_id": "broken-auth-admin-login", "success": True, "skipped": False},
    ]
    lab_rows = [
        {"attack": {"attack_id": "sqli-product-search", "success": True,
                    "skipped": False}},
        {"attack": {"attack_id": "xss-product-review", "success": True,
                    "skipped": False}},
    ]
    report = compare_twin_lab(twin_rows, lab_rows)
    assert report["shared_attacks"] == 2
    assert report["agreements"] == 1
    assert report["agreement_rate"] == 0.5
    by_id = {row["attack_id"]: row for row in report["attacks"]}
    assert by_id["sqli-product-search"]["agree"] is True
    assert by_id["xss-product-review"]["divergence"] == -1
    assert by_id["broken-auth-admin-login"]["agree"] is False
    assert outcome_map(lab_rows)["xss-product-review"] is True
    assert twin_outcome_rows({
        "red_history": [{"action": "sql_injection", "success": True}]
    }) == [{"attack_id": "sqli-product-search", "success": True,
            "skipped": False}]
