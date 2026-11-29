"""Kaggle GPU pilot: prompt ensemble on a sample of both domains, then evaluation.

POOLS selects the candidate pools: "stress" is the original top-popular pool
(evaluated with evaluate_ensemble.py and power_analysis.py);
"popularity_matched" and "retrieval" are the repaired benchmark built by
scripts/build_benchmark.py, always run with shuffled candidates and evaluated
with evaluate_debiased.py (validation-fitted calibration, test-split scores).

This file is the job template. kaggle/build_kernel.py appends the project
source as an embedded archive and writes a pushable kernel to kaggle/build/.
Everything the run produces lands in /kaggle/working/pilot, which Kaggle keeps
as the notebook output.
"""

import base64
import hashlib
import io
import json
import os
import queue
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

MODEL = os.environ.get("PILOT_MODEL", "qwen2.5:3b-instruct")
# Ollama IDs of the frozen models (Addendum v5 for 3B; recorded at first use for the others).
EXPECTED_DIGESTS = {
    "qwen2.5:3b-instruct": "357c53fb659c",
    "qwen2.5:7b-instruct": "845dbda0ea48",
    "llama3.2:3b": "a80c4f17acd5",
    "gemma3:4b": "68ceab7e468a",
    "llama3.2:1b": "baf6a787fdff",
}
EXPECTED_DIGEST = EXPECTED_DIGESTS.get(MODEL)
OLLAMA_VERSION = "0.32.15"  # pinned in EXPERIMENT_SPEC.md Addendum v5
# Prompts served at once per GPU (Addendum v30). 1 reproduces every earlier
# run; more batches requests on each server, with one worker per slot. Each
# slot then gets a 16k context (prompts stay under 5k tokens), so the
# key-value cache fits a T4.
NUM_PARALLEL = int(os.environ.get("PILOT_NUM_PARALLEL", "1"))
CONTEXT_LENGTH = 32768 if NUM_PARALLEL == 1 else 16384
PILOT_SESSIONS = int(os.environ.get("PILOT_SESSIONS", "300"))
# Candidates per pool (target plus negatives); 20 unless a run says otherwise.
POOL_SIZE = int(os.environ.get("PILOT_POOL_SIZE", "20"))
PLANNED_SESSIONS = 3000
# "fixed" keeps the stored pool order; "shuffled" gives every prompt its own
# seeded candidate order (run_ensemble.py --shuffle-candidates).
CONDITIONS = os.environ.get("PILOT_CONDITIONS", "fixed").split(",")
POOLS = os.environ.get("PILOT_POOLS", "stress").split(",")
# Item context shown to every ensemble member: "title" or "genre" (title plus
# genres; on Amazon the genres include the platform).
CONTEXT = os.environ.get("PILOT_CONTEXT", "title")
WORDINGS = ("baseline_scores_v1", "wording_direct_v1", "wording_preference_v1", "wording_detailed_v1")
BENCHMARK_POOLS = (
    "popularity_matched", "retrieval", "random", "attribute_matched", "recency_matched",
)
# Addendum v8 experiments: "wording" (the original four wordings x CONTEXT),
# "strategy" (baseline + seven strategy prompts, title context) and "context"
# (baseline wording x the four four-field context variants; retired in
# Addendum v15, kept only to reproduce Experiment 2). Addendum v15 adds
# "context2b" (baseline wording x the five semantic contexts, no co-purchase).
# Addendum v20 adds "grounded" (the eight strategy prompts x the co-purchase
# context, each shown the candidate order it saw in the title-only run).
# Addendum v27 adds "evidence" (the same, with the evidence-rule score added
# to the co-purchase fields; Experiment 4). Addendum v28 adds
# "evidence_guided" (Experiment 5: Experiment 4 plus a sentence suggesting the
# score be given weight) and "choice" (Experiment 6: the Experiment 3 context,
# answered with one letter whose token probabilities score the candidates).
# Addendum v29 adds "strict_choice" (Experiment 7: the Experiment 3 fields
# plus the evidence rule as a strict sentence in words, answered with letters).
# Addendum v32 adds "rated_choice" (Experiment 8: Experiment 6 with the
# user's own history ratings, then a second pass over its own top five).
EXPERIMENT = os.environ.get("PILOT_EXPERIMENT", "wording")
STRATEGY_PROMPTS = (
    "baseline_scores_v1", "next_step_v2", "long_term_taste_v2", "closest_match_v2",
    "rule_out_rank_v2", "preference_enjoy_v2", "preference_pick_now_v2", "skip_risk_v2",
)
FIELD_CONTEXTS = ("context_content_v2", "context_crowd_v2", "context_personal_v2", "context_collab_v2")
SEMANTIC_CONTEXTS = (
    "context_content_v2", "context_crowd_v2", "context_personal_v2",
    "context_subgenre_v2", "context_format_v2",
)
CONTEXT_EXPERIMENTS = ("context", "context2b")
GROUNDING_CONTEXT = "context_collab_v2"
EVIDENCE_CONTEXT = "context_evidence_v1"
GUIDED_EVIDENCE_CONTEXT = "context_evidence_v2"
STRICT_EVIDENCE_CONTEXT = "context_evidence_v3"
RATED_CONTEXT = "context_collab_rated_v1"
COUNTS_CONTEXT = "context_collab_v3"
ANON_COUNTS_CONTEXT = "context_collab_v3_anon"
TITLE_CONTEXT = "context_title_v1"
# Second-pass experiments and the item fields their second pass shows.
RERANK_EXPERIMENTS = {"rated_choice": RATED_CONTEXT, "rotation_rerank": RATED_CONTEXT,
                      "counts_choice": COUNTS_CONTEXT,
                      # Addendum v37 (Experiment 10g): titles hidden; counts hidden.
                      "anon_counts_choice": ANON_COUNTS_CONTEXT, "title_choice": TITLE_CONTEXT}
# Addendum v35 (Experiment 9a): second pass only, with all five cyclic
# rotations, over Experiment 8 first-pass orders shipped with the kernel.
RERANK_ONLY_EXPERIMENTS = ("rotation_rerank",)
# Addendum v37 (Experiment 10e): SASRec scored on shipped session lists, no LLM.
SASREC_INPUT_DIR = "kaggle_inputs/sasrec_sessions"
# Addendum v37 (Experiment 10f): the confirmation sample uses seed 1 and
# excludes every session of the seed-0 sample.
SAMPLE_SEED = int(os.environ.get("PILOT_SAMPLE_SEED", "0"))
# Addendum v38 (Experiment 10h): a sample seed of 2 or more also excludes every
# session listed here (all sessions of all earlier runs, per domain).
USED_SESSIONS_DIR = "kaggle_inputs/used_sessions"
RERANK_INPUT_DIR = "kaggle_inputs/first_pass"
RERANK_ARGS = {"rated_choice": [], "rotation_rerank": ["--orders", "rotations", "--combine", "mean_logprob"],
               "counts_choice": ["--orders", "rotations", "--combine", "mean_logprob"],
               "anon_counts_choice": ["--orders", "rotations", "--combine", "mean_logprob"],
               "title_choice": ["--orders", "rotations", "--combine", "mean_logprob"]}
# Experiments whose candidate order per (session, prompt) is keyed to the
# title-only run, so only the context or answer format changes.
TITLE_KEYED_EXPERIMENTS = ("grounded", "evidence", "evidence_guided", "choice", "strict_choice", "rated_choice",
                           "counts_choice", "anon_counts_choice", "title_choice")
# Experiments answered with one letter scored by its token probabilities.
CHOICE_EXPERIMENTS = ("choice", "strict_choice", "rated_choice", "rotation_rerank", "counts_choice",
                      "anon_counts_choice", "title_choice")
# Addendum v28 diagnostics: the first EXTRA_CHUNKS chunks of the L2 sample
# (100 sessions) run once more, unchanged (Experiment 5: repeat noise) or
# with the letters reversed (Experiment 6: label bias). Not part of the
# pre-registered comparisons' sessions.
EXTRA_UNITS = {"evidence_guided": ("repeat", []),
               "choice": ("reversed", ["--answer-format", "choice_reversed"])}
EXTRA_CHUNKS = int(os.environ.get("PILOT_EXTRA_CHUNKS", "4"))
# Ladder levels L1 (random), L3 (attribute_matched) and L4 (recency_matched)
# use a seeded subset of the L2 (popularity_matched) sample, so every level
# scores the same users (L4 only those of them that are matchable).
LADDER_SESSIONS = int(os.environ.get("PILOT_LADDER_SESSIONS", "300"))
SAMPLED_POOLS = ("popularity_matched", "random", "attribute_matched", "recency_matched")
MAX_RUNTIME_MINUTES = 660  # total budget, inside Kaggle's 12-hour limit

PROJECT = Path("/tmp/project")
OUT = Path("/kaggle/working/pilot")

DOMAINS = {
    # Retired in Addendum v15; kept to reproduce the earlier MovieLens runs.
    "movielens": {
        "prefix": "ml1m",
        "extra": [
            "--examples", "data/processed/ml1m_leave_one_out.jsonl",
            "--candidates", "data/processed/ml1m_candidate_pools.jsonl",
        ],
        "popularity": "data/processed/ml1m_item_popularity.json",
        "popularity_domain": "movielens",
    },
    "amazon_games": {
        "prefix": "amazon_games",
        "extra": [
            "--examples", "data/processed/amazon_games_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_games_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_games_items.jsonl",
        ],
        "popularity": "data/processed/amazon_games_item_popularity.json",
        "popularity_domain": "amazon-games",
    },
    "amazon_movies": {
        "prefix": "amazon_movies",
        "extra": [
            "--examples", "data/processed/amazon_movies_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_movies_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_movies_items.jsonl",
        ],
        "popularity": "data/processed/amazon_movies_item_popularity.json",
        "popularity_domain": "amazon-movies",
    },
    # Addendum v10: the movie-only and TV-only halves of Movies & TV, one GPU each.
    "amazon_film": {
        "prefix": "amazon_film",
        "extra": [
            "--examples", "data/processed/amazon_film_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_film_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_film_items.jsonl",
        ],
        "popularity": "data/processed/amazon_film_item_popularity.json",
        "popularity_domain": "amazon-film",
    },
    "amazon_tv": {
        "prefix": "amazon_tv",
        "extra": [
            "--examples", "data/processed/amazon_tv_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_tv_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_tv_items.jsonl",
        ],
        "popularity": "data/processed/amazon_tv_item_popularity.json",
        "popularity_domain": "amazon-tv",
    },
    # Addendum v12: Books and CDs & Vinyl, one GPU each.
    "amazon_books": {
        "prefix": "amazon_books",
        "extra": [
            "--examples", "data/processed/amazon_books_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_books_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_books_items.jsonl",
        ],
        "popularity": "data/processed/amazon_books_item_popularity.json",
        "popularity_domain": "amazon-books",
    },
    "amazon_music": {
        "prefix": "amazon_music",
        "extra": [
            "--examples", "data/processed/amazon_music_leave_one_out.jsonl",
            "--candidates", "data/processed/amazon_music_candidate_pools.jsonl",
            "--items-file", "data/processed/amazon_music_items.jsonl",
        ],
        "popularity": "data/processed/amazon_music_item_popularity.json",
        "popularity_domain": "amazon-music",
    },
}
PREPARE_SCRIPTS = {
    "movielens": ["scripts/prepare_movielens.py"],
    "amazon_games": ["scripts/prepare_amazon_games.py"],
    "amazon_movies": ["scripts/prepare_amazon_movies.py"],
    "amazon_film": ["scripts/prepare_amazon_movies.py", "--media", "movie"],
    "amazon_tv": ["scripts/prepare_amazon_movies.py", "--media", "tv"],
    "amazon_books": ["scripts/prepare_amazon_media.py", "--domain", "amazon_books"],
    "amazon_music": ["scripts/prepare_amazon_media.py", "--domain", "amazon_music"],
}
# Addendum v9: which domains this kernel runs.
SELECTED_DOMAINS = os.environ.get("PILOT_DOMAINS", "movielens,amazon_games").split(",")
DOMAINS = {name: DOMAINS[name] for name in SELECTED_DOMAINS}
# One Ollama server per GPU. Both take work units from one queue, so neither
# idles while the other still has work (sessions are independent and every
# (session, member) pair has its own shuffle seed, so units merge exactly).
GPU_PORTS = (11434, 11435)
CHUNK_SESSIONS = 25


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(cmd, **kwargs):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    subprocess.run(cmd, check=True, **kwargs)


def extract_project():
    PROJECT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
        tar.extractall(PROJECT, filter="data")
    # Plain import path instead of `pip install -e`: no build dependencies to fetch.
    os.environ["PYTHONPATH"] = str(PROJECT / "src")


def check_internet():
    # Only the sites this run downloads from: Ollama, Hugging Face (Amazon data)
    # and GroupLens only when MovieLens is selected, so an outage of an unused
    # site cannot stop the run.
    urls = ["https://ollama.com", "https://huggingface.co"]
    if "movielens" in SELECTED_DOMAINS:
        urls.append("https://files.grouplens.org")
    for url in urls:
        try:
            urllib.request.urlopen(url, timeout=20)
        except OSError as exc:
            raise RuntimeError(
                f"No internet access to {url} ({exc}). Enable Internet for this "
                "notebook; Kaggle requires a phone-verified account."
            ) from exc


def install_ollama():
    run("apt-get install -y -qq zstd pciutils > /dev/null 2>&1 || true", shell=True)
    try:
        run(f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh",
            shell=True)
    except subprocess.CalledProcessError:
        log(f"WARNING: pinned Ollama {OLLAMA_VERSION} failed to install; using latest")
        run("curl -fsSL https://ollama.com/install.sh | sh", shell=True)
    return subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()


def gpu_names():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                            capture_output=True, text=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def start_server(port, gpu_index):
    env = dict(os.environ,
               OLLAMA_HOST=f"127.0.0.1:{port}",
               OLLAMA_CONTEXT_LENGTH=str(CONTEXT_LENGTH),
               OLLAMA_NUM_PARALLEL=str(NUM_PARALLEL),
               OLLAMA_KEEP_ALIVE="-1",
               CUDA_VISIBLE_DEVICES=str(gpu_index))
    handle = open(OUT / f"ollama_{port}.log", "w")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=handle, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2)
            log(f"Ollama up on port {port} (GPU {gpu_index})")
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"Ollama on port {port} did not start")


def model_digest():
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True,
                            env=dict(os.environ, OLLAMA_HOST="127.0.0.1:11434"))
    for line in result.stdout.splitlines():
        if line.startswith(MODEL):
            return line.split()[1]
    return None


def warm_up(port):
    """Load the model onto this server's GPU before timing starts."""
    body = json.dumps({"model": MODEL, "prompt": "ok", "stream": False,
                       "options": {"num_predict": 1}}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=600).read()


def check_logprobs(port):
    """Choice answers need token probabilities: stop early if the server gives none."""
    body = json.dumps({"model": MODEL, "max_tokens": 1, "temperature": 0, "logprobs": True,
                       "top_logprobs": 20,
                       "messages": [{"role": "user", "content": "Answer with one letter: A or B?"}]}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    choice = json.loads(urllib.request.urlopen(request, timeout=600).read())["choices"][0]
    top = ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
    if not top:
        raise RuntimeError(f"Ollama on port {port} returned no top_logprobs; choice answers cannot be scored")
    log(f"port {port} returns {len(top)} top_logprobs")
    return len(top)


def prepare_data():
    python = sys.executable
    for domain in DOMAINS:
        run([python, *PREPARE_SCRIPTS[domain]], cwd=PROJECT)
    for spec in DOMAINS.values():
        run([python, "scripts/build_item_popularity.py", "--domain",
             spec["popularity_domain"]], cwd=PROJECT)
    if set(POOLS) & set(BENCHMARK_POOLS):
        for domain, spec in DOMAINS.items():
            run([python, "scripts/build_benchmark.py", "--domain", domain,
                 "--pool-size", str(POOL_SIZE)], cwd=PROJECT)
            # Rerankers only matter where the retriever found the target; an
            # unretrieved target is a miss end to end whatever the reranker does.
            processed = PROJECT / "data/processed"
            source = processed / f"{spec['prefix']}_pool_retrieval.jsonl"
            with source.open() as handle, (processed / f"{spec['prefix']}_pool_retrieval_found.jsonl").open("w") as out:
                for line in handle:
                    if json.loads(line)["target_retrieved"]:
                        out.write(line)
            write_sampled_pools(processed, spec["prefix"])
    # Keep the subset fingerprint so it can be checked against the local build.
    for prefix in ("amazon_movies", "amazon_film", "amazon_tv", "amazon_books", "amazon_music"):
        for name in (f"{prefix}_subset.summary.json", f"{prefix}_benchmark_summary.json"):
            source = PROJECT / "data/processed" / name
            if source.is_file():
                (OUT / name).write_text(source.read_text())


def write_sampled_pools(processed, prefix):
    """Fix the sessions every ladder level runs on.

    L2 uses the same draw as the earlier benchmark pilots (run_ensemble's
    --sample-size 500 --sample-seed 0 over the pool file sorted by session),
    so those results stay comparable; L1 and L3 use a seeded subset of it.
    """
    import random as _random
    with (processed / f"{prefix}_pool_popularity_matched.jsonl").open() as handle:
        ordered = sorted((json.loads(line) for line in handle), key=lambda r: str(r["session_id"]))
    main = [r["session_id"] for r in _random.Random(0).sample(ordered, min(PILOT_SESSIONS, len(ordered)))]
    if SAMPLE_SEED != 0:
        used = set(main)  # the seed-0 sample of every earlier run
        if SAMPLE_SEED >= 2:
            # Addendum v38: also every session of any earlier run (seed 0, the
            # seed-1 confirmation and the early pilots), listed from results/.
            listed = PROJECT / USED_SESSIONS_DIR / f"{prefix}.json"
            used |= set(json.loads(listed.read_text()))
        used = {str(s) for s in used}
        rest = [r for r in ordered if str(r["session_id"]) not in used]
        main = [r["session_id"] for r in _random.Random(SAMPLE_SEED).sample(rest, min(PILOT_SESSIONS, len(rest)))]
    ladder = set(_random.Random(1).sample(main, min(LADDER_SESSIONS, len(main))))
    for pool in SAMPLED_POOLS:
        keep = set(main) if pool == "popularity_matched" else ladder
        with (processed / f"{prefix}_pool_{pool}.jsonl").open() as handle, \
                (processed / f"{prefix}_pool_{pool}_pilot.jsonl").open("w") as out:
            for line in handle:
                if json.loads(line)["session_id"] in keep:
                    out.write(line)


def pool_args(domain, pool):
    """run_ensemble.py arguments selecting a domain's examples and pool file."""
    spec = DOMAINS[domain]
    if pool == "stress":
        return list(spec["extra"])
    items = ["--items-file", f"data/processed/{spec['prefix']}_items.jsonl"] if domain != "movielens" else []
    pool_file = "retrieval_found" if pool == "retrieval" else pool
    if EXPERIMENT != "wording" and pool in SAMPLED_POOLS:
        pool_file = f"{pool}_pilot"
    return [
        "--examples", f"data/processed/{spec['prefix']}_clean_examples.jsonl",
        "--candidates", f"data/processed/{spec['prefix']}_pool_{pool_file}.jsonl",
        *items,
    ]


def run_name(domain, pool, condition):
    name = f"{domain}_{condition}" if pool == "stress" else f"{domain}_{pool}_{condition}"
    if EXPERIMENT != "wording":
        return f"{name}_{EXPERIMENT}"
    return name if CONTEXT == "title" else f"{name}_{CONTEXT}"


def member_args():
    if EXPERIMENT == "strategy":
        members = [f"{p}:context_title_v1" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "grounded":
        members = [f"{p}:{GROUNDING_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "evidence":
        members = [f"{p}:{EVIDENCE_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "evidence_guided":
        members = [f"{p}:{GUIDED_EVIDENCE_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "choice":
        members = [f"{p}:{GROUNDING_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "strict_choice":
        members = [f"{p}:{STRICT_EVIDENCE_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "rated_choice":
        members = [f"{p}:{RATED_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "counts_choice":
        members = [f"{p}:{COUNTS_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "anon_counts_choice":
        members = [f"{p}:{ANON_COUNTS_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "title_choice":
        members = [f"{p}:{TITLE_CONTEXT}" for p in STRATEGY_PROMPTS]
    elif EXPERIMENT == "context":
        members = [f"baseline_scores_v1:{c}" for c in FIELD_CONTEXTS]
    elif EXPERIMENT == "context2b":
        members = [f"baseline_scores_v1:{c}" for c in SEMANTIC_CONTEXTS]
    else:
        members = [f"{w}:context_{CONTEXT}_v1" for w in WORDINGS]
    return [arg for member in members for arg in ("--member", member)]


def sample_args(pool):
    # v8 runs read pre-sampled pool files so every ladder level scores the same users.
    if EXPERIMENT != "wording" and pool in SAMPLED_POOLS:
        return []
    return ["--sample-size", str(PILOT_SESSIONS), "--sample-seed", "0"]


def chunked(pool):
    # v8 runs read pre-sampled pool files, so they can be cut into work units.
    return EXPERIMENT != "wording" and pool in SAMPLED_POOLS


def write_chunks(domain, pool):
    """Cut a pre-sampled pool file into work units of CHUNK_SESSIONS sessions."""
    processed = PROJECT / "data/processed"
    prefix = DOMAINS[domain]["prefix"]
    with (processed / f"{prefix}_pool_{pool}_pilot.jsonl").open() as handle:
        lines = [line if line.endswith("\n") else line + "\n" for line in handle if line.strip()]
    names = []
    for index in range(0, len(lines), CHUNK_SESSIONS):
        name = f"{prefix}_pool_{pool}_pilot_chunk{index // CHUNK_SESSIONS}.jsonl"
        (processed / name).write_text("".join(lines[index:index + CHUNK_SESSIONS]))
        names.append(name)
    return names


def plan_units(plan):
    """Every work unit of the plan, in plan order."""
    units = []
    for pool, condition in plan:
        for domain in DOMAINS:
            name = run_name(domain, pool, condition)
            parts = [(name, pool_args(domain, pool))]
            if chunked(pool):
                parts = []
                for index, chunk in enumerate(write_chunks(domain, pool)):
                    args = pool_args(domain, pool)
                    args[args.index("--candidates") + 1] = f"data/processed/{chunk}"
                    parts.append((f"{name}_chunk{index}", args))
            for label, args in parts:
                units.append({"run": (pool, condition), "name": name, "label": label,
                              "domain": domain, "pool": pool, "condition": condition,
                              "args": args, "output": OUT / f"{label}_pilot_trials.jsonl",
                              "log": OUT / f"{label}_run.log", "done": threading.Event()})
    return units


def answer_args():
    return ["--answer-format", "choice"] if EXPERIMENT in CHOICE_EXPERIMENTS else []


def extra_units(plan):
    """Addendum v28 diagnostic units, queued after every planned unit."""
    if EXPERIMENT not in EXTRA_UNITS or ("popularity_matched", "shuffled") not in plan:
        return []
    tag, answer = EXTRA_UNITS[EXPERIMENT]
    units = []
    for domain in DOMAINS:
        name = f"{run_name(domain, 'popularity_matched', 'shuffled')}_{tag}"
        prefix = DOMAINS[domain]["prefix"]
        for index in range(EXTRA_CHUNKS):
            args = pool_args(domain, "popularity_matched")
            args[args.index("--candidates") + 1] = (
                f"data/processed/{prefix}_pool_popularity_matched_pilot_chunk{index}.jsonl")
            label = f"{name}_chunk{index}"
            units.append({"run": ("extra", tag), "name": name, "label": label, "domain": domain,
                          "pool": "popularity_matched", "condition": "shuffled", "args": args,
                          "answer": answer, "output": OUT / f"{label}_pilot_trials.jsonl",
                          "log": OUT / f"{label}_run.log", "done": threading.Event()})
    return units


def run_unit(unit, port, minutes):
    cmd = [sys.executable, "scripts/run_ensemble.py",
           "--provider", "chat-completions", "--model", MODEL,
           "--base-url", f"http://127.0.0.1:{port}/v1",
           "--domain", unit["domain"], *unit["args"], *member_args(),
           *sample_args(unit["pool"]),
           "--continue-on-error", "--resume",
           "--max-runtime-minutes", str(minutes),
           "--output", str(unit["output"]),
           *unit.get("answer", answer_args())]
    if unit["condition"] == "shuffled":
        cmd += ["--shuffle-candidates", "--shuffle-seed", "0"]
        if EXPERIMENT in TITLE_KEYED_EXPERIMENTS:
            # Same order per (session, prompt) as Experiment 1, so only the context changes.
            cmd += ["--shuffle-key-context", "context_title_v1"]
    log(f"starting {unit['label']} on port {port}: " + " ".join(cmd))
    with unit["log"].open("w") as handle:
        code = subprocess.run(cmd, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT).returncode
    log(f"{unit['label']} finished with exit code {code}")
    return code


def rerank_units():
    """Addendum v32 second-pass units, one per domain and pool."""
    units = []
    for domain, spec in DOMAINS.items():
        prefix = spec["prefix"]
        for pool in POOLS:
            name = run_name(domain, pool, "shuffled")
            args = ["--domain", domain, "--examples", f"data/processed/{prefix}_clean_examples.jsonl",
                    "--items-file", f"data/processed/{prefix}_items.jsonl",
                    "--context", RERANK_EXPERIMENTS[EXPERIMENT], *RERANK_ARGS[EXPERIMENT]]
            if EXPERIMENT in RERANK_ONLY_EXPERIMENTS:
                args += ["--first-pass", f"{RERANK_INPUT_DIR}/{prefix}_{pool}.jsonl"]
            else:
                args += ["--trials", str(OUT / f"{name}_pilot_trials.jsonl"),
                         "--pools", f"data/processed/{prefix}_pool_{pool}.jsonl",
                         "--first-pass-context", RERANK_EXPERIMENTS[EXPERIMENT],
                         "--write-first-pass", str(OUT / f"{name}_first_pass.jsonl")]
            units.append({"label": f"{name}_rerank", "args": args, "output": OUT / f"{name}_rerank.jsonl",
                          "log": OUT / f"{name}_rerank.log", "done": threading.Event()})
    return units


def rerank_worker(port, work, started, failures):
    while True:
        try:
            unit = work.get_nowait()
        except queue.Empty:
            return
        left = MAX_RUNTIME_MINUTES - (time.time() - started) / 60
        cmd = [sys.executable, "scripts/rerank_top5.py", *unit["args"], "--model", MODEL,
               "--base-url", f"http://127.0.0.1:{port}/v1", "--output", str(unit["output"]),
               "--resume", "--max-runtime-minutes", str(max(int(left), 1))]
        log(f"starting {unit['label']} on port {port}: " + " ".join(cmd))
        try:
            with unit["log"].open("w") as handle:
                if subprocess.run(cmd, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT).returncode != 0:
                    failures.append(unit["label"])
        except Exception as error:
            log(f"{unit['label']} raised {error!r}")
            failures.append(unit["label"])
        finally:
            unit["done"].set()


def gpu_worker(port, work, started, failures):
    """Take the next work unit whenever this GPU's server is free."""
    while True:
        try:
            unit = work.get_nowait()
        except queue.Empty:
            return
        left = MAX_RUNTIME_MINUTES - (time.time() - started) / 60
        try:
            if left < 1:
                log(f"skipping {unit['label']}: runtime budget spent")
            elif run_unit(unit, port, int(left)) != 0:
                failures.append(unit["label"])
        except Exception as error:  # a worker must always release its unit
            log(f"{unit['label']} raised {error!r}")
            failures.append(unit["label"])
        finally:
            unit["done"].set()


def merge_run(name, units):
    """Merge a run's work units into one trials file, in session order as one run writes it."""
    if len(units) == 1 and units[0]["label"] == name:
        return
    records, logs = [], []
    for unit in units:
        if unit["output"].is_file():
            records += [line for line in unit["output"].read_text().splitlines() if line.strip()]
            unit["output"].unlink()
        if unit["log"].is_file():
            logs.append(unit["log"].read_text())
            unit["log"].unlink()
    records.sort(key=lambda line: str(json.loads(line)["session_id"]))
    (OUT / f"{name}_pilot_trials.jsonl").write_text("".join(line + "\n" for line in records))
    (OUT / f"{name}_run.log").write_text("".join(logs))


def max_prompt_tokens(path):
    largest = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            for trial in json.loads(line).get("member_trials", []):
                usage = trial.get("usage") or {}
                largest = max(largest, int(usage.get("prompt_tokens") or 0))
    return largest


def analyse_benchmark(pool, condition):
    summary = {}
    for domain, spec in DOMAINS.items():
        name = run_name(domain, pool, condition)
        trials = OUT / f"{name}_pilot_trials.jsonl"
        report_path = OUT / f"{name}_pilot_debiased.json"
        run([sys.executable, "scripts/evaluate_debiased.py", "--trials", str(trials),
             "--pools", f"data/processed/{spec['prefix']}_pool_{pool}.jsonl",
             "--popularity-file", spec["popularity"],
             "--output", str(report_path)], cwd=PROJECT)
        report = json.loads(report_path.read_text())
        without_collab = None
        if EXPERIMENT == "context":
            # Addendum v14: the same trials without the co-purchase context.
            without_path = OUT / f"{name}_pilot_debiased_without_context_collab_v2.json"
            run([sys.executable, "scripts/evaluate_debiased.py", "--trials", str(trials),
                 "--pools", f"data/processed/{spec['prefix']}_pool_{pool}.jsonl",
                 "--popularity-file", spec["popularity"], "--exclude-member", "context_collab_v2",
                 "--output", str(without_path)], cwd=PROJECT)
            without_collab = json.loads(without_path.read_text())
        hybrid_path = OUT / f"{name}_pilot_hybrid.json"
        run([sys.executable, "scripts/evaluate_hybrid.py", "--domain", domain, "--trials", str(trials),
             "--pools", f"data/processed/{spec['prefix']}_pool_{pool}.jsonl",
             "--output", str(hybrid_path)], cwd=PROJECT)
        hybrid = json.loads(hybrid_path.read_text())
        summary[domain] = {
            "hybrid_mrr": {m: round(v["RR"], 4) for m, v in hybrid["methods"].items()},
            "hybrid_llm_weight": hybrid["fitted_on_validation"]["llm_weight"],
            "hybrid_primary": {k: {"diff": round(v["mean_difference"], 4), "p": round(v["p_value"], 4)}
                               for k, v in hybrid["primary_comparisons"].items()},
            "test_sessions": report["test_sessions_all_members_parsed"],
            "validation_sessions": report["validation_sessions"],
            "preselected_single_prompt": report["preselected_single_prompt"],
            "mrr": {m: round(v["RR"], 4) for m, v in report["methods"].items()},
            "primary": {k: {"diff": round(v["mean_difference"], 4), "p_holm": round(v["p_holm"], 4)}
                        for k, v in report["primary_comparisons"].items()},
            "rwra": {k: {"diff": round(v["mean_difference"], 4), "p_holm": round(v["p_holm"], 4)}
                     for k, v in report.get("rwra_comparisons", {}).items()},
            "member_test_mrr": {m.split(":")[1] if EXPERIMENT in CONTEXT_EXPERIMENTS else m.split(":")[0]: round(v, 4)
                                for m, v in report.get("test_mrr_by_member", {}).items()},
            "member_agreement_tau_b": report.get("member_agreement_tau_b"),
            "max_prompt_tokens": max_prompt_tokens(trials),
        }
        if "retrieval_recall_test" in report:
            summary[domain]["retrieval_recall_test"] = round(report["retrieval_recall_test"], 4)
        if without_collab is not None:
            summary[domain]["without_collab"] = {
                "mrr": {m: round(v["RR"], 4) for m, v in without_collab["methods"].items()},
                "primary": {k: {"diff": round(v["mean_difference"], 4), "p_holm": round(v["p_holm"], 4)}
                            for k, v in without_collab["primary_comparisons"].items()},
                "preselected_single_prompt": without_collab["preselected_single_prompt"],
            }
    return summary


def analyse(condition):
    summary = {}
    for domain, spec in DOMAINS.items():
        trials = OUT / f"{domain}_{condition}_pilot_trials.jsonl"
        metrics = OUT / f"{domain}_{condition}_pilot_metrics.json"
        power = OUT / f"{domain}_{condition}_pilot_power.json"
        run([sys.executable, "scripts/evaluate_ensemble.py", "--input", str(trials),
             "--output", str(metrics), "--popularity-file", spec["popularity"]], cwd=PROJECT)
        run([sys.executable, "scripts/power_analysis.py", "--input", str(trials),
             "--output", str(power), "--planned-sessions", str(PLANNED_SESSIONS)], cwd=PROJECT)
        report = json.loads(power.read_text())
        conditions = json.loads(metrics.read_text())["conditions"]
        summary[domain] = {
            "hr_at_10": {name: round(c["metrics"]["HR@10"], 3)
                         for name, c in conditions.items()},
            "pilot_sessions": report["pilot_sessions"],
            "max_prompt_tokens": max_prompt_tokens(trials),
            "verdicts": {name: result["verdict"]
                         for name, result in report["comparisons"].items()},
        }
    return summary


def run_sasrec(started):
    """Addendum v37, Experiment 10e: train and score SASRec per domain (no LLM)."""
    prepare_data()
    summary = {}
    for domain, spec in DOMAINS.items():
        prefix = spec["prefix"]
        out = OUT / f"{prefix}_sasrec.csv"
        cmd = [sys.executable, "scripts/sasrec_baseline.py", "--domain", domain,
               "--sessions", f"{SASREC_INPUT_DIR}/{prefix}.jsonl", "--output", str(out)]
        log("$ " + " ".join(cmd))
        with (OUT / f"{prefix}_sasrec.log").open("w") as handle:
            code = subprocess.run(cmd, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT).returncode
        summary[domain] = {"exit_code": code, "rows": sum(1 for _ in open(out)) - 1 if out.is_file() else 0}
    manifest = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "experiment": EXPERIMENT,
                "domains": list(DOMAINS), "gpus": gpu_names(),
                "code_sha256": hashlib.sha256(PAYLOAD.encode()).hexdigest(),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    extract_project()
    check_internet()
    if EXPERIMENT == "sasrec":
        run_sasrec(started)
        return
    ollama_version = install_ollama()
    gpus = gpu_names()
    log(f"GPUs: {gpus}")
    for index, port in enumerate(GPU_PORTS):
        start_server(port, index % max(len(gpus), 1))
    run(["ollama", "pull", MODEL], env=dict(os.environ, OLLAMA_HOST="127.0.0.1:11434"))
    digest = model_digest()
    if EXPECTED_DIGEST is not None and digest != EXPECTED_DIGEST:
        log(f"WARNING: model digest {digest} differs from frozen {EXPECTED_DIGEST}")
    for port in GPU_PORTS:
        warm_up(port)
    top_logprobs = [check_logprobs(port) for port in GPU_PORTS] if EXPERIMENT in CHOICE_EXPERIMENTS else None

    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "model": MODEL,
        "model_digest": digest,
        "expected_digest": EXPECTED_DIGEST,
        "ollama_version": ollama_version,
        "ollama_version_pinned": OLLAMA_VERSION,
        "context_length": CONTEXT_LENGTH,
        "num_parallel": NUM_PARALLEL,
        "gpus": gpus,
        "pilot_sessions_per_domain": PILOT_SESSIONS,
        "pool_size": POOL_SIZE,
        "conditions": CONDITIONS,
        "pools": POOLS,
        "domains": list(DOMAINS),
        "context": CONTEXT,
        "experiment": EXPERIMENT,
        "answer_format": "choice" if EXPERIMENT in CHOICE_EXPERIMENTS else "scores",
        "top_logprobs_returned": top_logprobs,
        "ladder_sessions_per_domain": LADDER_SESSIONS,
        "sample_seed": SAMPLE_SEED,
        "code_sha256": hashlib.sha256(PAYLOAD.encode()).hexdigest(),
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    prepare_data()
    summary = {}
    # Benchmark pools are only ever run shuffled: calibration needs it.
    plan = [] if EXPERIMENT in RERANK_ONLY_EXPERIMENTS else [
        (pool, condition) for pool in POOLS for condition in CONDITIONS
        if pool == "stress" or condition == "shuffled"]
    units = plan_units(plan)
    extras = extra_units(plan)
    work = queue.Queue()
    for unit in units + extras:
        work.put(unit)
    failures = []
    for port in GPU_PORTS:
        for _ in range(NUM_PARALLEL):
            threading.Thread(target=gpu_worker, args=(port, work, started, failures), daemon=True).start()
    # Analyse each level as soon as its units are done, while the GPUs go on.
    for pool, condition in plan:
        run_units = [unit for unit in units if unit["run"] == (pool, condition)]
        for unit in run_units:
            unit["done"].wait()
        failed = [unit["label"] for unit in run_units if unit["label"] in failures]
        if failed:
            raise RuntimeError(f"{', '.join(failed)} failed; see their run logs")
        for domain in DOMAINS:
            name = run_name(domain, pool, condition)
            merge_run(name, [unit for unit in run_units if unit["name"] == name])
        key = condition if pool == "stress" else f"{pool}_{condition}"
        summary[key] = analyse(condition) if pool == "stress" else analyse_benchmark(pool, condition)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    # Addendum v28 diagnostics: merged into their own trials files, analysed offline.
    for unit in extras:
        unit["done"].wait()
    for name in dict.fromkeys(unit["name"] for unit in extras):
        merge_run(name, [unit for unit in extras if unit["name"] == name])
    summary["context_ok"] = all(
        domain["max_prompt_tokens"] < CONTEXT_LENGTH
        for runs in summary.values() for domain in runs.values())
    if EXPERIMENT in RERANK_EXPERIMENTS:
        # Addendum v32: the second pass runs once every first pass is done.
        reranks, rerank_failures, work = rerank_units(), [], queue.Queue()
        for unit in reranks:
            work.put(unit)
        for port in GPU_PORTS:
            for _ in range(NUM_PARALLEL):
                threading.Thread(target=rerank_worker, args=(port, work, started, rerank_failures),
                                 daemon=True).start()
        for unit in reranks:
            unit["done"].wait()
        summary["rerank_sessions"] = {
            unit["label"]: (sum(1 for _ in open(unit["output"])) if unit["output"].is_file() else 0)
            for unit in reranks}
        summary["rerank_failures"] = rerank_failures
    if extras:
        summary["extra_runs"] = {name: sum(1 for _ in open(OUT / f"{name}_pilot_trials.jsonl"))
                                 for name in dict.fromkeys(unit["name"] for unit in extras)}
    summary["elapsed_minutes"] = round((time.time() - started) / 60, 1)
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log("SUMMARY\n" + json.dumps(summary, indent=2))
