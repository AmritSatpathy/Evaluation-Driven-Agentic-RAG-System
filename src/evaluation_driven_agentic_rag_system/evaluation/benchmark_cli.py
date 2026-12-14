"""Local CPU benchmark entry point and frozen-label review validation."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

from .dataset import Dataset, ReviewStatus, Split

COMMAND = "eval-benchmark"
LABEL_COMMAND = "eval-benchmark-label-review"


def add_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        COMMAND, help="Fit and run the matched CPU A–F benchmark"
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reranker-dir", type=Path, required=True)
    parser.add_argument(
        "--guard-calibration",
        type=Path,
        default=Path("corpus/grounding-validation-v1.json"),
    )
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--generation-model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warm-repeats", type=int, default=2)
    parser.add_argument("--cold-cases", type=int, default=1)
    parser.add_argument("--label-review", type=Path)
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="Run with draft labels and report proxy metrics",
    )
    parser.add_argument("--plot", action="store_true", help="Write benchmark figures")

    label = commands.add_parser(
        LABEL_COMMAND, help="Export frozen cases for label review"
    )
    label.add_argument("dataset", type=Path)


def _test_rows(dataset: Dataset, manifest_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_bytes())
    split_file = manifest_path.parent / manifest["splits"]["test"]["file"]
    raw_split = split_file.read_bytes()
    if sha256(raw_split).hexdigest() != dataset.split_hashes[Split.TEST]:
        raise ValueError("The frozen test split changed while loading its review")
    rows = [json.loads(line) for line in raw_split.decode("utf-8").splitlines() if line]
    return rows


def label_packet(dataset: Dataset, manifest_path: Path) -> dict:
    sources = json.loads(dataset.sources_path.read_bytes())["documents"]
    return {
        "schema_version": 1,
        "kind": "heldout_label_review",
        "dataset_sha256": dataset.sha256,
        "split_sha256": dataset.split_hashes[Split.TEST],
        "reviewer": "",
        "source_urls": {entry["filename"]: entry["source"] for entry in sources},
        "cases": [
            {**row, "decision": None} for row in _test_rows(dataset, manifest_path)
        ],
    }


def label_reviews(
    dataset: Dataset, manifest_path: Path, review_path: Path | None
) -> set[str]:
    known = {
        case.id
        for case in dataset.examples
        if case.split == Split.TEST
        and case.review_status == ReviewStatus.HUMAN_REVIEWED
    }
    if review_path is None:
        return known
    packet = json.loads(review_path.read_bytes())
    if (
        packet.get("schema_version") != 1
        or packet.get("kind") != "heldout_label_review"
        or packet.get("dataset_sha256") != dataset.sha256
        or packet.get("split_sha256") != dataset.split_hashes[Split.TEST]
        or not isinstance(packet.get("reviewer"), str)
        or not packet["reviewer"].strip()
    ):
        raise ValueError(
            "The completed label review must identify its reviewer and frozen test split"
        )
    originals = {row["id"]: row for row in _test_rows(dataset, manifest_path)}
    reviewed = set()
    for item in packet["cases"]:
        row = item.copy()
        decision = row.pop("decision")
        case_id = row["id"]
        if originals.pop(case_id, None) != row or decision not in ("approve", "reject"):
            raise ValueError(
                "Review cases must match the frozen labels and have a decision"
            )
        if decision == "approve":
            reviewed.add(case_id)
    if originals:
        raise ValueError("The label review must cover every test case")
    return reviewed


def _local(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("The benchmark requires dedicated loopback service endpoints")
    return url.rstrip("/") + "/"


def execute(args: argparse.Namespace, dataset: Dataset) -> dict:
    try:
        import httpx
        from qdrant_client import QdrantClient

        from ..generation.calibrate_grounding import calibrate
        from ..generation.grounding import RELEVANCE_MIN, SUPPORT_MIN
        from ..generation.providers import OllamaGenerator
        from ..retrieval.embeddings import FastEmbedProvider
        from ..retrieval.rerank import FastEmbedReranker
        from .benchmark import run_benchmark
    except ModuleNotFoundError as exc:
        raise ValueError("Install the benchmark extra to run this command") from exc

    reviewed = label_reviews(dataset, args.dataset, args.label_review)
    test_count = len([case for case in dataset.examples if case.split == Split.TEST])
    if (
        not reviewed or (args.label_review is None and len(reviewed) != test_count)
    ) and not args.exploratory:
        raise ValueError(
            "Test labels require independent review or an explicit exploratory run"
        )
    calibration = calibrate(args.guard_calibration)
    fitted = calibration["metrics"]
    if (
        fitted["relevance"]["selected_threshold"],
        fitted["support"]["selected_threshold"],
    ) != (RELEVANCE_MIN, SUPPORT_MIN):
        raise ValueError(
            "The guard policy differs from its frozen validation calibration"
        )
    qdrant_url, ollama_url = _local(args.qdrant_url), _local(args.ollama_url)
    model = (
        args.generation_model
        if ":" in args.generation_model.rsplit("/", 1)[-1]
        else (args.generation_model + ":latest")
    )
    with (
        httpx.Client(base_url=ollama_url, trust_env=False, timeout=30) as chat,
        closing(
            QdrantClient(url=qdrant_url, timeout=10, check_compatibility=False)
        ) as qdrant,
    ):

        def listing(route: str) -> list[dict]:
            return chat.get(route).raise_for_status().json()["models"]

        try:
            local = next(
                (item for item in listing("api/tags") if item["name"] == model), None
            )
            if not local or not local.get("digest"):
                raise ValueError("The configured Ollama model has no local revision")
            version = chat.get("api/version").raise_for_status().json()["version"]
            chat.post(
                "api/generate", json={"model": model, "stream": False}
            ).raise_for_status()
            loaded = [item for item in listing("api/ps") if item["name"] == model]
            if not loaded or loaded[0].get("size_vram") != 0:
                raise ValueError(
                    "The benchmark requires a verified CPU-only Ollama model"
                )
        except httpx.HTTPError as exc:
            raise ValueError(
                f"Local Ollama preflight failed ({type(exc).__name__})"
            ) from None

        def unload() -> None:
            chat.post(
                "api/generate",
                json={
                    "model": model,
                    "keep_alive": 0,
                    "stream": False,
                },
            ).raise_for_status()
            deadline = monotonic() + 10
            while any(item["name"] == model for item in listing("api/ps")):
                if monotonic() >= deadline:
                    raise ValueError(
                        "Ollama did not release the model for a cold trial"
                    )
                sleep(0.05)

        try:
            summary = run_benchmark(
                dataset,
                args.output_dir,
                qdrant,
                FastEmbedProvider(args.model_dir),
                args.snapshot_dir,
                FastEmbedReranker(args.reranker_dir),
                OllamaGenerator(chat, model, retries=0),
                generation_identity={
                    "name": model,
                    "revision": local["digest"],
                    "ollama_version": version,
                    "allocated_vram_bytes": 0,
                },
                seed=args.seed,
                repeats=args.warm_repeats,
                cold_cases=args.cold_cases,
                reset_model=unload,
                label_reviews=reviewed,
                guard_calibration=calibration,
            )
        except httpx.HTTPError as exc:
            raise ValueError(
                f"Local benchmark transport failed ({type(exc).__name__})"
            ) from None
    if args.plot:
        from .benchmark_plots import write_plots, write_validation_plot

        write_plots(summary, args.output_dir)
        write_validation_plot(
            json.loads((args.output_dir / "freeze.json").read_bytes()), args.output_dir
        )
    return {
        "output_dir": str(args.output_dir),
        "held_out_cases": summary["held_out_cases"],
        "reviewed_labels": summary["reviewed_labels"],
        "arms": list(summary["warm"]),
        "warm_requests": sum(arm["requests"] for arm in summary["warm"].values()),
        "model_cold_requests": sum(
            arm["requests"] for arm in summary["model_cold"].values()
        ),
    }
