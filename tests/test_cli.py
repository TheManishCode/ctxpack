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


def test_text_format_writes_the_selected_chunks_as_the_prompt_they_describe(tmp_path, capsys):
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "second", "tokens": 10, "relevance": 0.9, "text": "the second passage"},
                {"id": "first", "tokens": 10, "relevance": 0.2, "text": "the first passage"},
                {"id": "left", "tokens": 500, "relevance": 9.0, "text": "the expensive one"},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "25", "--format", "text"]) == 0
    assert capsys.readouterr().out == "the second passage\n\nthe first passage\n"


def test_text_format_refuses_when_a_selected_chunk_has_no_text(tmp_path, capsys):
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "silent", "tokens": 10, "relevance": 1.0},
                {"id": "loud", "tokens": 10, "relevance": 0.5, "text": "a passage"},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "25", "--format", "text"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "silent" in captured.err


def test_explain_cannot_be_combined_with_text_format(tmp_path, capsys):
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps([{"id": "one", "tokens": 10, "relevance": 1.0, "text": "a passage"}]), encoding="utf-8"
    )
    assert main([str(source), "--budget", "25", "--format", "text", "--explain"]) == 2
    assert "--explain" in capsys.readouterr().err


def test_text_format_with_nothing_selected_writes_no_prompt_at_all(tmp_path, capsys):
    """A redirect to a file must give an empty file, not a file holding one blank line."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps([{"id": "big", "tokens": 50, "relevance": 1.0, "text": "a passage"}]), encoding="utf-8"
    )
    assert main([str(source), "--budget", "10", "--format", "text"]) == 0
    assert capsys.readouterr().out == ""


def test_a_relevance_floor_keeps_a_cheap_irrelevant_chunk_out_of_the_prompt(tmp_path, capsys):
    """Filling the budget is not the goal; a chunk below the floor is noise however little it costs."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "good", "tokens": 40, "relevance": 0.9, "text": "the useful passage"},
                {"id": "noise", "tokens": 5, "relevance": 0.05, "text": "barely related"},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "100", "--min-relevance", "0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["selected_ids"] == ["good"]
    # a floor nothing reaches selects nothing rather than failing, because relevance is the caller's own scale
    assert main([str(source), "--budget", "100", "--min-relevance", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["selected_ids"] == []
    assert main([str(source), "--budget", "100", "--min-relevance", "-1"]) == 2
    assert "min-relevance" in capsys.readouterr().err


def test_explain_says_a_chunk_was_dropped_by_the_relevance_floor(tmp_path, capsys):
    """Without this, "why is this passage not in the prompt" has no answer for the chunks the floor removed."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "good", "tokens": 40, "relevance": 0.9, "text": "the useful passage"},
                {"id": "noise", "tokens": 5, "relevance": 0.05, "text": "barely related"},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "100", "--min-relevance", "0.5", "--explain"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["selected_ids"] == ["good"]
    assert {row["id"]: row["reason"] for row in document["rejected"]} == {"noise": "below the relevance floor 0.5"}


def test_a_reserved_answer_share_is_kept_out_of_the_prompt_budget(tmp_path, capsys):
    """The budget is the model's window, and the answer comes out of the same window: filling it all with context leaves
    the reply nowhere to go."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "big", "tokens": 60, "relevance": 0.9, "text": "a long passage"},
                {"id": "small", "tokens": 20, "relevance": 0.5, "text": "a short passage"},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "100", "--reserve", "50"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["selected_ids"] == ["small"]
    assert document["used_tokens"] <= 50

    assert main([str(source), "--budget", "100", "--reserve", "100"]) == 2
    assert "reserve" in capsys.readouterr().err


def test_a_reserve_larger_than_the_budget_names_the_reserve_not_the_packer(tmp_path, capsys):
    """With a budget of zero the reserve check was skipped, so the error came from inside the packer as
    "budget cannot be negative" and pointed at the wrong flag."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(json.dumps([{"id": "a", "tokens": 10, "relevance": 1.0, "text": "x"}]), encoding="utf-8")
    assert main([str(source), "--budget", "0", "--reserve", "5"]) == 2
    assert "reserve" in capsys.readouterr().err
    assert main([str(source), "--budget", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["selected_ids"] == []


def test_explain_covers_the_chunks_deduplication_removed(tmp_path, capsys):
    """`--explain` promises every chunk that was not selected; a duplicate that was dropped was missing from it, so the
    one report that answers "why is this passage missing" had a hole in it."""
    import json

    passage = "the same passage, word for word, in both chunks"
    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "first", "tokens": 10, "relevance": 0.9, "text": passage},
                {"id": "second", "tokens": 10, "relevance": 0.8, "text": passage},
            ]
        ),
        encoding="utf-8",
    )
    assert main([str(source), "--budget", "100", "--dedup-threshold", "0.9", "--explain"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["selected_ids"] == ["first"]
    reasons = {row["id"]: row["reason"] for row in document["rejected"]}
    assert "second" in reasons and "duplicate" in reasons["second"]


def test_the_report_says_how_much_of_the_budget_was_reserved(tmp_path, capsys):
    """`used_tokens` alone cannot reconstruct the split: a reader has to know what was held back for the answer."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(json.dumps([{"id": "a", "tokens": 10, "relevance": 1.0, "text": "x"}]), encoding="utf-8")
    assert main([str(source), "--budget", "100", "--reserve", "40"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["reserved"] == 40
    assert main([str(source), "--budget", "100"]) == 0
    assert json.loads(capsys.readouterr().out)["reserved"] == 0


def test_the_explanation_lists_rejections_in_the_order_the_input_gave_them(tmp_path, capsys):
    """A reviewer reads the report next to the input; rejections in the packer's internal order make that a hunt."""
    import json

    source = tmp_path / "candidates.json"
    source.write_text(
        json.dumps(
            [
                {"id": "first", "tokens": 5, "relevance": 0.2, "text": "a"},
                {"id": "second", "tokens": 500, "relevance": 0.9, "text": "b"},
                {"id": "third", "tokens": 5, "relevance": 0.1, "text": "c"},
            ]
        ),
        encoding="utf-8",
    )
    # `first` is dropped by the floor and `second` by the budget: two different reasons, and the input put them in the
    # other order than the reasons are gathered in
    assert main([str(source), "--budget", "10", "--min-relevance", "0.5", "--explain"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["selected_ids"] == []
    assert [row["id"] for row in document["rejected"]] == ["first", "second", "third"]


def test_the_report_names_the_budget_it_packed_against(tmp_path, capsys):
    """`used_tokens: 10` says nothing on its own: a reader of the report had to go back to the command line to learn
    what the ten was spent out of, and a stored report lost that entirely."""
    source = tmp_path / "chunks.json"
    source.write_text(
        '[{"id": "a", "tokens": 5, "relevance": 0.9, "text": "alpha"},'
        ' {"id": "b", "tokens": 8, "relevance": 0.5, "text": "beta"}]',
        encoding="utf-8",
    )

    assert main([str(source), "--budget", "10", "--reserve", "2", "--explain"]) == 0
    document = json.loads(capsys.readouterr().out)

    assert document["budget"] == 10
    assert document["reserved"] == 2
    assert document["used_tokens"] <= document["budget"] - document["reserved"]


def test_the_prompt_says_on_stderr_what_it_left_out(tmp_path, capsys):
    """The text output is the prompt itself, so a chunk dropped as a duplicate or by the floor simply was not there, and
    the person who asked for the prompt had no way to see that anything had been removed."""
    source = tmp_path / "chunks.json"
    source.write_text(
        '[{"id": "a", "tokens": 4, "relevance": 0.9, "text": "the same passage"},'
        ' {"id": "b", "tokens": 4, "relevance": 0.8, "text": "the same passage"},'
        ' {"id": "c", "tokens": 4, "relevance": 0.05, "text": "barely related"}]',
        encoding="utf-8",
    )

    assert (
        main([str(source), "--budget", "20", "--dedup-threshold", "0.9", "--min-relevance", "0.5", "--format", "text"])
        == 0
    )
    captured = capsys.readouterr()

    assert "the same passage" in captured.out
    assert "barely related" not in captured.out
    assert "1 duplicate" in captured.err
    assert "1 below the relevance floor" in captured.err


def test_a_malformed_input_names_the_file_it_came_from(tmp_path, capsys):
    """The decode error and the record errors named no file, so a caller with more than one input could not tell which
    one to open."""
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert main([str(broken), "--budget", "10"]) == 2
    err = capsys.readouterr().err
    assert str(broken) in err

    wrong = tmp_path / "wrong.json"
    wrong.write_text('[{"id": "a", "tokens": -1, "relevance": 1.0, "text": "x"}]', encoding="utf-8")
    assert main([str(wrong), "--budget", "10"]) == 2
    assert str(wrong) in capsys.readouterr().err
