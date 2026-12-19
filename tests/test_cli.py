import json

import pytest

from moe_compress.cli import resume

GOLDS = ["1", "2", "3"]
CFG = {"ratio": 0.1, "max_tokens": 512}


def row(i, gold):
    return json.dumps({"i": i, "gold": gold, "out": "x\u2028y"}, ensure_ascii=False) + "\n"


def test_resume_keeps_rows_and_drops_torn_line(tmp_path):
    out = tmp_path / "new" / "a.jsonl"
    assert resume(out, CFG, GOLDS) == []
    out.write_text(row(0, "1") + row(1, "2") + row(2, "3")[:9])
    assert [r["i"] for r in resume(out, CFG, GOLDS)] == [0, 1]
    assert out.read_text() == row(0, "1") + row(1, "2")  # appending now starts on a fresh line


@pytest.mark.parametrize("cfg,golds", [({**CFG, "ratio": 0.2}, GOLDS), (CFG, ["1", "9", "3"]), (CFG, ["1"])])
def test_resume_refuses_mismatch_and_leaves_file(tmp_path, cfg, golds):
    out = tmp_path / "a.jsonl"
    resume(out, CFG, GOLDS)
    out.write_text(row(0, "1") + row(1, "2"))
    with pytest.raises(SystemExit):
        resume(out, cfg, golds)
    assert out.read_text() == row(0, "1") + row(1, "2")


def test_resume_refuses_file_without_settings(tmp_path):
    out = tmp_path / "a.jsonl"
    out.write_text(row(0, "1"))
    with pytest.raises(SystemExit):
        resume(out, CFG, GOLDS)
    assert out.read_text() == row(0, "1")
