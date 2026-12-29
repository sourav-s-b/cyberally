import json

import pytest

from environment.lab.telemetry import (TELEMETRY_SCHEMA_VERSION,
                                       flow_records_from_outcomes,
                                       load_jsonl, make_record,
                                       parse_ebpf_event,
                                       parse_juice_shop_log_line,
                                       parse_proxy_log_line, utc_now_iso,
                                       validate_record, write_jsonl)


def test_make_record_redacts_secrets_and_normalizes_time():
    record = make_record(
        timestamp="2026-12-29T12:00:00.123456789Z",
        source="proxy_access",
        event_type="http_access",
        fields={"path": "/", "Authorization": "Bearer secret",
                "nested": {"cookie": "abc", "ok": 1}},
    )
    validate_record(record)
    assert record["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert record["origin"] == "real_lab"
    assert record["time_unit"] == "wall_clock"
    assert record["timestamp"] == "2026-12-29T12:00:00.123456+00:00"
    assert record["fields"]["Authorization"] == "[redacted]"
    assert record["fields"]["nested"]["cookie"] == "[redacted]"
    assert record["fields"]["nested"]["ok"] == 1


def test_validate_rejects_wrong_origin_unit_or_missing_fields():
    record = make_record(timestamp=utc_now_iso(), source="http_probe",
                         event_type="http_request", fields={"status": 200})
    for key, value in (("origin", "simulated"),
                       ("time_unit", "sim_tick"),
                       ("schema_version", "v0")):
        bad = dict(record)
        bad[key] = value
        with pytest.raises(ValueError):
            validate_record(bad)
    missing = dict(record)
    missing.pop("timestamp")
    with pytest.raises(ValueError):
        validate_record(missing)


def test_parse_proxy_juice_and_ebpf_inputs():
    proxy = parse_proxy_log_line(json.dumps({
        "timestamp": "2026-12-29T12:00:00+00:00", "event": "access",
        "client_ip": "203.0.113.10", "method": "GET",
        "path": "/rest/products/search?q=x", "status": 200,
        "upstream_status": 200, "duration_ms": 1.5,
    }))
    validate_record(proxy)
    assert proxy["source"] == "proxy_access"
    assert proxy["fields"]["path"].startswith("/rest/products")
    assert proxy["fields"]["status"] == 200

    docker_line = json.dumps({
        "log": "info: server started\n", "stream": "stdout",
        "time": "2026-12-29T12:00:01.123456789Z"})
    juice = parse_juice_shop_log_line(docker_line)
    validate_record(juice)
    assert juice["source"] == "juice_shop_log"
    assert juice["fields"]["message"] == "info: server started"
    assert juice["timestamp"] == "2026-12-29T12:00:01.123456+00:00"

    plain = parse_juice_shop_log_line(
        "warn: something", timestamp="2026-12-29T12:00:02Z")
    assert plain["fields"]["level"] == "warn"
    with pytest.raises(ValueError):
        parse_juice_shop_log_line("no timestamp here")

    ebpf = parse_ebpf_event({
        "type": "connect", "ts_ns": 1_767_000_000_000_000_000,
        "pid": 123, "dst": "10.0.0.10:3000"})
    validate_record(ebpf)
    assert ebpf["source"] == "ebpf"
    assert ebpf["event_type"] == "ebpf_connect"
    with pytest.raises(ValueError):
        parse_ebpf_event({"type": "bogus", "ts": 1})


def test_flow_records_from_d6_outcome_and_jsonl_roundtrip(tmp_path):
    outcome = {
        "attack_id": "sqli-product-search", "action": "sql_injection",
        "timestamp": "2026-12-29T12:00:00+00:00",
        "requests": [
            {"method": "GET", "path": "/rest/products/search?q=a"},
            {"method": "GET", "path": "/rest/products/search?q=b"},
        ],
        "responses": [
            {"status": 200, "path": "/rest/products/search?q=a",
             "body_len": 10, "elapsed_ms": 1.2},
            {"status": 500, "path": "/rest/products/search?q=b",
             "body_len": 20, "elapsed_ms": 2.3},
        ],
    }
    records = flow_records_from_outcomes([outcome])
    assert len(records) == 2
    assert records[1]["fields"]["status"] == 500
    assert records[1]["fields"]["attack_id"] == "sqli-product-search"
    path = tmp_path / "telemetry.jsonl"
    assert write_jsonl(path, records) == 2
    loaded = load_jsonl(path)
    assert loaded == records

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"origin": "simulated"}) + "\n")
    with pytest.raises(ValueError) as exc:
        load_jsonl(bad)
    assert "bad.jsonl:1" in str(exc.value)
