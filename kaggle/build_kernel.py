"""Build a pushable Kaggle kernel for the GPU pilot.

Embeds the current src/, scripts/ and pyproject.toml into kaggle/pilot_job.py
and writes kaggle/build/{run_pilot.py,kernel-metadata.json}. Push it with:

    python kaggle/build_kernel.py --username <kaggle-user>
    kaggle kernels push -p kaggle/build
    kaggle kernels status <kaggle-user>/llm-session-reco-pilot

    kaggle kernels output <kaggle-user>/llm-session-reco-pilot -p data/processed/kaggle_pilot

Pass --model, --conditions (fixed, shuffled), --pools (stress,
popularity_matched, retrieval) and --sessions to pilot another setup; any
setup other than the original fixed-order 3B run gets its own kernel, e.g.
llm-session-reco-pilot-7b-fixed-shuffled.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_SLUG = "llm-session-reco-pilot"
DEFAULT_MODEL = "qwen2.5:3b-instruct"
KAGGLE_TITLE_LIMIT = 50


def _source_archive(extra: tuple[str, ...] = ()) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("pyproject.toml", "src", "scripts", *extra):
            tar.add(
                ROOT / name,
                arcname=name,
                filter=lambda info: None
                if "__pycache__" in info.name or info.name.endswith(".egg-info")
                else info,
            )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag to pilot")
    parser.add_argument(
        "--conditions",
        default="fixed",
        help="comma-separated candidate-order conditions: fixed, shuffled",
    )
    parser.add_argument(
        "--pools",
        default="stress",
        help="comma-separated pools: stress, popularity_matched, retrieval",
    )
    parser.add_argument("--context", default="title", choices=("title", "genre"),
                        help="item context shown to every ensemble member")
    parser.add_argument("--sessions", type=int, default=300, help="sessions per domain and pool")
    parser.add_argument("--pool-size", type=int, default=20, help="candidates per pool (target included)")
    parser.add_argument("--include", type=Path, action="append", default=[],
                        help="extra project directory to ship with the kernel (e.g. kaggle_inputs)")
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="session sample seed; not 0 = a fresh sample disjoint from seed 0 (Addendum v37)")
    parser.add_argument("--extra-chunks", type=int, default=4,
                        help="25-session chunks of the Addendum v28 diagnostics (0 skips them)")
    parser.add_argument("--num-parallel", type=int, default=1,
                        help="prompts served at once per GPU (1 reproduces earlier runs; Addendum v30)")
    parser.add_argument(
        "--experiment",
        default="wording",
        choices=("wording", "strategy", "context", "context2b", "grounded", "evidence",
                 "evidence_guided", "choice", "strict_choice", "rated_choice", "rotation_rerank",
                 "counts_choice", "sasrec", "anon_counts_choice", "title_choice"),
        help="ensemble members: original wordings, 8 strategy prompts (Experiment 1), "
        "5 semantic contexts (Experiment 2b), the 8 strategy prompts grounded with "
        "co-purchase evidence (Experiment 3, Addendum v20), the same plus the evidence-rule "
        "score (Experiment 4, Addendum v27), Experiment 4 with a sentence suggesting the "
        "score be weighted (evidence_guided, Experiment 5) or the Experiment 3 context "
        "answered with one letter scored by its probabilities (choice, Experiment 6; both "
        "Addendum v28), the Experiment 3 fields with the evidence rule as a strict sentence, "
        "answered with letters "
        "(strict_choice, Experiment 7, Addendum v29), Experiment 6 with history ratings and a "
        "second pass over its top five (rated_choice, Experiment 8, Addendum v32), or the retired 4 contexts "
        "with co-purchase (context; only to reproduce Experiment 2)",
    )
    parser.add_argument("--ladder-sessions", type=int, default=300,
                        help="sessions per domain on each ladder level other than L2")
    parser.add_argument("--domains", required=True,
                        help="comma-separated domains (at most two, to fit Kaggle's 12-hour limit): "
                        "amazon_games, amazon_film, amazon_tv, amazon_books, amazon_music; retired, "
                        "only to reproduce earlier runs: movielens, amazon_movies. Both GPUs share "
                        "all the work")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "kaggle" / "build")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if not conditions or set(conditions) - {"fixed", "shuffled"}:
        parser.error("--conditions must list fixed and/or shuffled")
    pools = [p.strip() for p in args.pools.split(",") if p.strip()]
    allowed_pools = {
        "stress", "popularity_matched", "retrieval", "random", "attribute_matched",
        "recency_matched",
    }
    if not pools or set(pools) - allowed_pools:
        parser.error(f"--pools must be drawn from {sorted(allowed_pools)}")
    if set(pools) - {"stress"} and "shuffled" not in conditions:
        parser.error("benchmark pools run shuffled only; include shuffled in --conditions")

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    allowed_domains = {
        "movielens", "amazon_games", "amazon_movies", "amazon_film", "amazon_tv",
        "amazon_books", "amazon_music",
    }
    if not domains or set(domains) - allowed_domains:
        parser.error(f"--domains must be drawn from {sorted(allowed_domains)}")
    # A second-pass-only run is short, so it may cover all five domains.
    if len(domains) > (5 if args.experiment in ("rotation_rerank", "sasrec") else 2):
        parser.error("--domains takes at most two domains (Kaggle's 12-hour limit)")
    # Addendum v38: a sample seed of 2 or more excludes the listed earlier sessions.
    if args.sample_seed >= 2:
        missing = [d for d in domains
                   if Path(f"kaggle_inputs/used_sessions/{d}.json") not in [Path(p) for p in args.include]]
        if missing:
            parser.error(f"--sample-seed {args.sample_seed} needs --include kaggle_inputs/used_sessions/<domain>.json "
                         f"for {', '.join(missing)}")
    # Addendum v15: MovieLens, the combined Movies & TV domain and the
    # co-purchase context experiment are retired from runs.
    retired = sorted(set(domains) & {"movielens", "amazon_movies"})
    if args.experiment == "context":
        retired.append("experiment 'context' (co-purchase context)")
    if retired:
        print(f"note: retired in Addendum v15, building only to reproduce earlier runs: "
              f"{', '.join(retired)}", file=sys.stderr)

    # The original fixed-order 3B run keeps the base kernel; every other setup
    # gets its own kernel so a new run never replaces earlier outputs.
    size = args.model.split(":")[-1].split("-")[0]
    family = args.model.split(":")[0].lower()
    if not family.startswith("qwen"):
        # Other model families get their own kernels, never a Qwen kernel's slug.
        size = re.sub(r"[^a-z0-9]", "", family) + f"-{size}"
    suffix = f"{size}-{'-'.join(conditions)}"
    if pools != ["stress"]:
        suffix = f"{size}-" + "-".join(p.replace("popularity_", "") for p in pools)
    if args.context != "title":
        suffix += f"-{args.context}"
    if args.experiment != "wording":
        suffix = f"{size}-{args.experiment.replace('_', '-')}-ladder"
        if "recency_matched" in pools:
            # Keep L1-L4 runs apart from the earlier L1-L3 kernels.
            suffix += "-l4"
    if set(domains) == {"amazon_games", "amazon_film", "amazon_tv", "amazon_books", "amazon_music"}:
        suffix += "-all5"  # all five Amazon domains (second-pass-only runs)
    elif domains != ["movielens", "amazon_games"]:
        suffix += "-" + "-".join(d.replace("amazon_", "") for d in domains)
    if args.pool_size != 20:
        # A different pool size is a different benchmark: never reuse a 20-item kernel.
        suffix += f"-p{args.pool_size}"
    if args.num_parallel != 1:
        suffix += f"-np{args.num_parallel}"
    if args.sample_seed != 0:
        suffix += f"-s{args.sample_seed}"  # a fresh sample never reuses a seed-0 kernel
    slug = KERNEL_SLUG
    if (args.model != DEFAULT_MODEL or conditions != ["fixed"] or pools != ["stress"]
            or args.context != "title" or args.experiment != "wording"
            or domains != ["movielens", "amazon_games"] or args.pool_size != 20
            or args.num_parallel != 1):
        slug = f"{KERNEL_SLUG}-{suffix}"
    title = "LLM Session Reco Pilot" + ("" if slug == KERNEL_SLUG else f" {suffix}")
    if len(title) > KAGGLE_TITLE_LIMIT:
        # Kaggle rejects longer titles, and a new kernel's slug must match its title.
        if len(f"LLM Reco {suffix}") > KAGGLE_TITLE_LIMIT:
            suffix = suffix.replace("-ladder", "")
        if len(f"LLM Reco {suffix}") > KAGGLE_TITLE_LIMIT:
            suffix = suffix.replace("-books-music", "-bm").replace("-film-tv", "-ft")
        title, slug = f"LLM Reco {suffix}", f"llm-reco-{suffix}"
        if len(title) > KAGGLE_TITLE_LIMIT:
            parser.error(f"kernel title '{title}' exceeds {KAGGLE_TITLE_LIMIT} characters")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    job = (ROOT / "kaggle" / "pilot_job.py").read_text(encoding="utf-8")
    script = (
        job.replace(
            'os.environ.get("PILOT_MODEL", "qwen2.5:3b-instruct")', repr(args.model)
        ).replace(
            'os.environ.get("PILOT_CONDITIONS", "fixed").split(",")', repr(conditions)
        ).replace(
            'os.environ.get("PILOT_POOLS", "stress").split(",")', repr(pools)
        ).replace(
            'int(os.environ.get("PILOT_SESSIONS", "300"))', repr(args.sessions)
        ).replace(
            'int(os.environ.get("PILOT_POOL_SIZE", "20"))', repr(args.pool_size)
        ).replace(
            'int(os.environ.get("PILOT_NUM_PARALLEL", "1"))', repr(args.num_parallel)
        ).replace(
            'int(os.environ.get("PILOT_EXTRA_CHUNKS", "4"))', repr(args.extra_chunks)
        ).replace(
            'int(os.environ.get("PILOT_SAMPLE_SEED", "0"))', repr(args.sample_seed)
        ).replace(
            'os.environ.get("PILOT_CONTEXT", "title")', repr(args.context)
        ).replace(
            'os.environ.get("PILOT_EXPERIMENT", "wording")', repr(args.experiment)
        ).replace(
            'int(os.environ.get("PILOT_LADDER_SESSIONS", "300"))', repr(args.ladder_sessions)
        ).replace(
            'os.environ.get("PILOT_DOMAINS", "movielens,amazon_games").split(",")', repr(domains)
        )
        + f"\n\nPAYLOAD = {_source_archive(tuple(str(p) for p in args.include))!r}\n\n"
        + 'if __name__ == "__main__":\n    main()\n'
    )
    (args.output_dir / "run_pilot.py").write_text(script, encoding="utf-8")
    metadata = {
        "id": f"{args.username}/{slug}",
        "title": title,
        "code_file": "run_pilot.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (args.output_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.output_dir} ({len(script) // 1024} KiB)")


if __name__ == "__main__":
    main()
