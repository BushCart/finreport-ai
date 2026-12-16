"""Plot the recorded HW4 load-test CSVs without modifying the source results."""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports" / "load_test"
OUTPUT = RESULTS / "figures"
SOURCES = {
    "search": "20261216T160738167501Z_3d3b8737fca34aec87f163c1c2a027c7.csv",
    "answer": "20261216T161321895540Z_7594d39a06cf4cbeb139e3c692f20809.csv",
}
NAVY = "#173451"
TEAL = "#168c91"
LIGHT_TEAL = "#64b9b5"
RED = "#c74c55"
GREEN = "#24856b"
CONFIG = "RTX 3060  |  Single worker  |  20 requests per scenario"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#ccd8df",
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "svg.hashsalt": "finreport-hw4-load-results",
    }
)


def read_results(endpoint):
    with (RESULTS / SOURCES[endpoint]).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if sorted(int(row["clients"]) for row in rows) != [1, 2, 4, 8] or any(
        row["endpoint"] != endpoint or int(row["requests"]) != 20 for row in rows
    ):
        raise ValueError(f"Unexpected scenarios in {SOURCES[endpoint]}")
    return sorted(rows, key=lambda row: int(row["clients"]))


def setup(title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.84))
    fig.text(0.5, 0.035, CONFIG, fontsize=9, color="#627986", ha="center")
    ax.set_title(title, loc="left", pad=18)
    ax.set_xlabel("Concurrent clients")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce6ea", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.png", dpi=200, metadata={"Software": "Matplotlib"})
    svg_path = OUTPUT / f"{name}.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    svg = svg_path.read_bytes().decode("utf-8")
    svg_path.write_bytes(
        re.sub(r"[ \t]+(?=\r?$)", "", svg, flags=re.MULTILINE).encode("utf-8")
    )
    plt.close(fig)


def latency_target(rows):
    fig, ax = setup("Answer Latency vs Target", "p95 latency (seconds)")
    clients = [int(row["clients"]) for row in rows]
    values = [float(row["p95_seconds"]) for row in rows]
    bars = ax.bar(
        range(len(rows)),
        values,
        color=[GREEN if v <= 15 else RED for v in values],
        width=0.6,
    )
    ax.axhline(15, color=NAVY, linestyle="--", linewidth=1.5, label="Target: 15 s")
    ax.bar_label(bars, labels=[f"{v:.2f} s" for v in values], padding=4, color=NAVY)
    ax.set_xticks(range(len(clients)), clients)
    ax.set_ylim(0, max(values) * 1.18)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "answer_latency_vs_target")


def percentiles(rows, endpoint, multiplier, unit):
    title = "Answer" if endpoint == "answer" else "Retrieval"
    fig, ax = setup(f"{title} Latency Percentiles", f"Latency ({unit})")
    x = list(range(len(rows)))
    for percentile, color in [("p50", NAVY), ("p95", TEAL), ("p99", LIGHT_TEAL)]:
        values = [float(row[f"{percentile}_seconds"]) * multiplier for row in rows]
        ax.plot(x, values, marker="o", linewidth=2, color=color, label=percentile)
    ax.set_xticks(x, [row["clients"] for row in rows])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    save(fig, f"{endpoint}_latency_percentiles")


def throughput(search, answer):
    fig, ax = setup("Throughput Scaling", "Search throughput (requests/s)")
    second = ax.twinx()
    x = list(range(len(search)))
    left = ax.plot(
        x,
        [float(r["requests_per_second"]) for r in search],
        marker="o",
        linewidth=2,
        color=NAVY,
        label="Search",
    )
    right = second.plot(
        x,
        [float(r["requests_per_second"]) for r in answer],
        marker="s",
        linewidth=2,
        color=TEAL,
        label="Answer",
    )
    second.set_ylabel("Answer throughput (requests/s)", color=TEAL)
    second.tick_params(axis="y", colors=TEAL)
    second.spines["top"].set_visible(False)
    ax.set_xticks(x, [row["clients"] for row in search])
    ax.set_ylim(0, max(float(r["requests_per_second"]) for r in search) * 1.15)
    second.set_ylim(0, max(float(r["requests_per_second"]) for r in answer) * 1.15)
    ax.legend(
        left + right,
        [line.get_label() for line in left + right],
        frameon=False,
        loc="lower right",
    )
    save(fig, "throughput_scaling")


def main():
    search, answer = read_results("search"), read_results("answer")
    latency_target(answer)
    percentiles(answer, "answer", 1, "seconds")
    percentiles(search, "search", 1000, "milliseconds")
    throughput(search, answer)


if __name__ == "__main__":
    main()
