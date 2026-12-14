"""Render measured benchmark trade-offs as a standalone figure."""

from pathlib import Path


def write_plots(summary: dict, output: Path) -> None:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    arms = list("ABCDEF")
    warm = summary["warm"]
    cold = summary["model_cold"]
    colors = ["#087f8c", "#5c677d", "#2f6690", "#007f5f", "#7a5195", "#b05430"]

    def metric(arm, name):
        return warm[arm]["metrics"][name]["mean"]

    def latency(arm, phase):
        return phase[arm]["latency"]["p50_ms"] if arm in phase else 0

    with rc_context({"svg.hashsalt": "rag-m12", "font.family": "DejaVu Sans"}):
        figure = Figure(figsize=(10, 6.8), layout="constrained")
        axes = figure.subplots(2, 2)
        time, quality, candidate, stages = axes.flat
        cols = range(len(arms))
        time.bar(
            [i - 0.18 for i in cols],
            [latency(arm, warm) for arm in arms],
            0.36,
            color="#2f6690",
            label="Warm",
        )
        if cold:
            time.bar(
                [i + 0.18 for i in cols],
                [latency(arm, cold) for arm in arms],
                0.36,
                color="#b05430",
                label="Model reset",
            )
        time.set(
            xticks=list(cols),
            xticklabels=arms,
            ylabel="Request p50 (ms)",
            title="Observed request latency",
        )
        time.legend(frameon=False)

        for arm, color in zip(arms, colors, strict=True):
            points = warm[arm]["usage"]
            tokens = [
                points[key]["mean"]
                for key in ("reported_input_tokens", "reported_output_tokens")
            ]
            recall = metric(arm, "known_context_recall")
            if recall is not None and all(value is not None for value in tokens):
                quality.scatter(sum(tokens), recall, color=color)
                quality.annotate(
                    arm,
                    (sum(tokens), recall),
                    xytext=(3, 4),
                    textcoords="offset points",
                )
        quality.set(
            xlabel="Mean reported input + output tokens",
            ylabel="Known context recall",
            ylim=(0, 1.08),
            title="Evidence coverage and token use",
        )

        retrieval = summary["retrieval"]["summary"]
        order = ["bm25", "dense", "hybrid", "hybrid+rerank"]
        candidate.bar(
            order,
            [retrieval[key]["passage"]["recall"] for key in order],
            color=colors[:4],
        )
        candidate.set(
            ylim=(0, 1.08),
            ylabel="Known passage recall",
            title=f"Held-out recall@{summary['retrieval']['cutoff']}",
        )

        nodes = ("retrieve", "rerank", "generate", "verify_claims")
        for i, node in enumerate(nodes):
            values = [
                warm[arm]["stage_latency_ms"].get(node, {}).get("mean", 0)
                for arm in arms
            ]
            stages.bar(
                [index + (i - 1.5) * 0.2 for index in cols], values, 0.2, label=node
            )
        stages.set(
            xticks=list(cols),
            xticklabels=arms,
            ylabel="Mean per stage call (ms)",
            title="Stage timings when executed",
        )
        stages.legend(frameon=False, fontsize="small")
        for axis in axes.flat:
            axis.spines[["right", "top"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
            axis.set_axisbelow(True)
        figure.suptitle(
            f"M12 CPU pilot · {summary['held_out_cases']} frozen test cases · draft-label metrics"
        )
        figure.savefig(output / "tradeoffs.svg", metadata={"Date": None})


def write_validation_plot(freeze: dict, output: Path) -> None:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context(
        {"svg.hashsalt": "rag-m12-validation", "font.family": "DejaVu Sans"}
    ):
        figure = Figure(figsize=(9, 4), layout="constrained")
        axes = figure.subplots(1, 2, sharey=True)
        for cap, axis in zip((2, 4), axes, strict=True):
            grouped = {}
            for row in freeze["validation_grid"]:
                if row["context_chunks"] != cap:
                    continue
                chunk = row["chunking"]
                label = f"{chunk['strategy']} {chunk['size']}/{chunk['overlap']}"
                grouped.setdefault(label, []).append(row)
            for name, rows in grouped.items():
                rows = sorted(rows, key=lambda row: row["shortlist"])
                axis.plot(
                    [row["shortlist"] for row in rows],
                    [row["mean_known_context_recall"] for row in rows],
                    marker="o",
                    label=name,
                )
            axis.set(
                title=f"Up to {cap} excerpts",
                xlabel="Retrieval shortlist",
                xticks=[8, 16],
                ylim=(0, 1.05),
            )
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("Mean known fitted-context recall")
        axes[1].legend(frameon=False, fontsize="small")
        figure.suptitle("M12 validation · chunking, shortlist depth and context budget")
        figure.savefig(output / "validation.svg", metadata={"Date": None})


def write_review_plot(review: dict, benchmark: dict, output: Path) -> None:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"svg.hashsalt": "rag-m12-review", "font.family": "DejaVu Sans"}):
        figure = Figure(figsize=(9, 4), layout="constrained")
        risk, faithfulness = figure.subplots(1, 2)
        for arm, color in (("D", "#007f5f"), ("E", "#7a5195")):
            selective = review["selective_performance"][arm]
            if (value := selective["risk"]) is not None:
                coverage = selective["answer_coverage"]
                risk.scatter(coverage, value, color=color)
                risk.annotate(
                    arm, (coverage, value), xytext=(4, 4), textcoords="offset points"
                )
            if (value := selective["faithfulness"]["mean"]) is not None:
                latency = benchmark["warm"][arm]["latency"]["p95_ms"]
                faithfulness.scatter(latency, value, color=color)
                faithfulness.annotate(
                    arm, (latency, value), xytext=(4, 4), textcoords="offset points"
                )
        risk.set(
            xlim=(0, 1.07),
            ylim=(0, 1.07),
            xlabel="Document answer coverage",
            ylabel="Observed failure among assessed answers",
            title="Risk and coverage",
        )
        faithfulness.set(
            ylim=(0, 1.07),
            xlabel="Warm request p95 (ms)",
            ylabel="Mean human faithfulness",
            title="Faithfulness and latency",
        )
        figure.suptitle("M12 blinded D/E review · approved document cases")
        figure.savefig(output / "reviewed-quality.svg", metadata={"Date": None})
