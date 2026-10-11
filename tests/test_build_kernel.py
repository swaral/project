import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metadata(tmp_path, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "kaggle" / "build_kernel.py"), "--username", "someone",
         "--output-dir", str(tmp_path), *args],
        check=True, capture_output=True,
    )
    return json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))


def test_long_kernel_title_is_shortened_and_matches_slug(tmp_path):
    meta = _metadata(
        tmp_path, "--experiment", "context2b", "--domains", "amazon_books,amazon_music",
        "--pools", "random,popularity_matched,attribute_matched,recency_matched",
        "--conditions", "shuffled",
    )
    assert len(meta["title"]) <= 50
    assert meta["title"] == "LLM Reco 3b-context2b-ladder-l4-books-music"
    assert meta["id"] == "someone/" + meta["title"].lower().replace(" ", "-")


def test_short_kernel_title_is_unchanged(tmp_path):
    meta = _metadata(tmp_path, "--domains", "amazon_games", "--conditions", "shuffled")
    assert meta["title"] == "LLM Session Reco Pilot 3b-shuffled-games"
    assert meta["id"] == "someone/llm-session-reco-pilot-3b-shuffled-games"


def test_grounded_experiment_reuses_title_orders(tmp_path):
    meta = _metadata(
        tmp_path, "--experiment", "grounded", "--domains", "amazon_film,amazon_tv",
        "--pools", "random,popularity_matched,attribute_matched", "--conditions", "shuffled",
        "--sessions", "600", "--ladder-sessions", "600",
    )
    assert meta["title"] == "LLM Session Reco Pilot 3b-grounded-ladder-film-tv"
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    assert "EXPERIMENT = 'grounded'" in script
    assert '"--shuffle-key-context", "context_title_v1"' in script


def test_other_model_family_never_reuses_a_qwen_kernel_slug(tmp_path):
    args = ("--experiment", "strategy", "--domains", "amazon_film,amazon_tv",
            "--pools", "random,popularity_matched,attribute_matched", "--conditions", "shuffled")
    qwen = _metadata(tmp_path, *args)
    llama = _metadata(tmp_path, *args, "--model", "llama3.2:3b")
    assert llama["id"] != qwen["id"]
    assert "llama32-3b" in llama["id"]
    assert len(llama["title"]) <= 50


def test_smaller_pool_gets_its_own_kernel_and_reaches_the_job(tmp_path):
    args = ("--experiment", "grounded", "--domains", "amazon_games",
            "--pools", "random,popularity_matched,attribute_matched", "--conditions", "shuffled")
    default = _metadata(tmp_path, *args)
    small = _metadata(tmp_path, *args, "--pool-size", "13")
    assert small["id"] != default["id"] and small["id"].endswith("-p13")
    assert "POOL_SIZE = 13" in (tmp_path / "run_pilot.py").read_text(encoding="utf-8")


def test_evidence_experiment_gets_its_own_kernel_and_reuses_title_orders(tmp_path):
    args = ("--domains", "amazon_games", "--pools", "random,popularity_matched,attribute_matched",
            "--conditions", "shuffled", "--sessions", "500")
    grounded = _metadata(tmp_path, "--experiment", "grounded", *args)
    evidence = _metadata(tmp_path, "--experiment", "evidence", *args)
    assert evidence["id"] != grounded["id"] and "evidence" in evidence["id"]
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    assert "EXPERIMENT = 'evidence'" in script
    assert 'TITLE_KEYED_EXPERIMENTS = ("grounded", "evidence"' in script


def test_experiments_5_and_6_get_their_own_kernels_and_diagnostic_units(tmp_path):
    args = ("--domains", "amazon_games", "--pools", "random,popularity_matched,attribute_matched",
            "--conditions", "shuffled", "--sessions", "500")
    ids = set()
    for experiment, extra in (("evidence_guided", "repeat"), ("choice", "reversed")):
        meta = _metadata(tmp_path, "--experiment", experiment, *args)
        assert len(meta["title"]) <= 50
        ids.add(meta["id"])
        script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
        assert f"EXPERIMENT = '{experiment}'" in script
        assert f'"{experiment}": ("{extra}"' in script
    assert len(ids) == 2


def test_batched_kernel_gets_its_own_name_and_reaches_the_job(tmp_path):
    args = ("--experiment", "grounded", "--domains", "amazon_books,amazon_music",
            "--pools", "random,popularity_matched,attribute_matched", "--conditions", "shuffled",
            "--model", "llama3.2:1b")
    default = _metadata(tmp_path, *args)
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    assert "NUM_PARALLEL = 1\n" in script
    batched = _metadata(tmp_path, *args, "--num-parallel", "4")
    assert batched["id"] != default["id"] and batched["id"].endswith("-np4")
    assert len(batched["title"]) <= 50
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    assert "NUM_PARALLEL = 4\n" in script
    assert "for _ in range(NUM_PARALLEL):" in script


def test_experiment_8_kernels_ship_their_inputs_and_run_the_second_pass(tmp_path):
    import base64
    import io
    import tarfile
    args = ("--model", "qwen2.5:7b-instruct", "--domains", "amazon_books,amazon_music",
            "--pools", "random,popularity_matched,attribute_matched", "--conditions", "shuffled",
            "--num-parallel", "4")
    rated = _metadata(tmp_path, "--experiment", "rated_choice", *args)
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    assert "EXPERIMENT = 'rated_choice'" in script and "def rerank_units():" in script
    rerank = _metadata(tmp_path, "--experiment", "rerank_exp6", *args, "--include", "kaggle_inputs")
    assert rerank["id"] != rated["id"] and len(rerank["title"]) <= 50 and len(rated["title"]) <= 50
    script = (tmp_path / "run_pilot.py").read_text(encoding="utf-8")
    payload = script.split("PAYLOAD = '")[1].split("'")[0]
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:gz") as tar:
        names = tar.getnames()
    assert "kaggle_inputs/exp6_first_pass/amazon_books_popularity_matched.jsonl" in names
    assert "scripts/rerank_top5.py" in names
