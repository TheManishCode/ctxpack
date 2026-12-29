"""Verify the file interface a retrieval pipeline can call."""

import json

from ctxpack.__main__ import main


def test_cli_returns_selection_and_explains_only_opt_in_deduplication(tmp_path, capsys):
    source = tmp_path / "contexts.json"
    records = [
        {"id": "earlier", "tokens": 60, "relevance": 0.9, "text": "same example"},
        {"id": "copy", "tokens": 20, "relevance": 0.9, "text": "same example"},
        {"id": "other", "tokens": 45, "relevance": 0.8, "text": "another result"},
    ]
    source.write_text(json.dumps(records), encoding="utf-8")
    assert main([str(source), "--budget", "80", "--dedup-threshold", "0.8"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected_ids"] == ["copy", "other"]
    assert result["used_tokens"] == 65
    assert result["removed_duplicates"] == [{"removed": "earlier", "kept": "copy", "similarity": 1.0}]
    assert main([str(source), "--budget", "80"]) == 0
    assert json.loads(capsys.readouterr().out)["removed_duplicates"] == []


def test_cli_rejects_invalid_numbers_and_ambiguous_ids_without_partial_json(tmp_path, capsys):
    source = tmp_path / "contexts.json"
    valid = {"id": "a", "tokens": 10, "relevance": 1.0}
    for records, message in (
        ([valid, valid], "duplicate id"),
        ([dict(valid, relevance=float("nan"))], "finite relevance"),
        ([dict(valid, tokens=True)], "tokens must be a positive integer"),
    ):
        source.write_text(json.dumps(records), encoding="utf-8")
        assert main([str(source), "--budget", "10"]) == 2
        result = capsys.readouterr()
        assert result.out == ""
        assert message in result.err


def test_explain_adds_the_reason_each_chunk_was_left_out(tmp_path, capsys):
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "huge", "tokens": 5000, "relevance": 9.0},
                {"id": "kept", "tokens": 100, "relevance": 0.5},
                {"id": "left", "tokens": 100, "relevance": 0.4},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "150"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert "rejected" not in plain
    assert main([str(source), "--budget", "150", "--explain"]) == 0
    explained = json.loads(capsys.readouterr().out)
    assert explained["selected_ids"] == plain["selected_ids"] == ["kept"]
    reasons = {row["id"]: row["reason"] for row in explained["rejected"]}
    assert reasons == {"huge": "costs more than the whole budget", "left": "no room left"}
