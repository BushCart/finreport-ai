"""Run HTTP load experiments against a running FinReport API."""

import argparse
import concurrent.futures
import csv
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests


def summarize(latencies, errors, timeouts, duration, clients, endpoint):
    n = len(latencies)
    values = np.asarray(latencies, dtype=float)
    return {
        "endpoint": endpoint,
        "clients": clients,
        "requests": n,
        "successes": n - errors,
        "errors": errors,
        "timeouts": timeouts,
        "error_rate": errors / n if n else 0,
        "timeout_rate": timeouts / n if n else 0,
        "mean_seconds": statistics.mean(latencies) if n else None,
        **{
            f"p{p}_seconds": float(np.percentile(values, p)) if n else None
            for p in (50, 95, 99)
        },
        "requests_per_second": n / duration if duration else 0,
        "duration_seconds": duration,
    }


def send(url, question, timeout):
    start = time.perf_counter()
    try:
        response = requests.post(url, json={"question": question}, timeout=timeout)
        return time.perf_counter() - start, not response.ok, False
    except requests.Timeout:
        return time.perf_counter() - start, True, True
    except requests.RequestException:
        return time.perf_counter() - start, True, False


def run(url, questions, count, warmup, clients, timeout, endpoint):
    target = url.rstrip("/") + "/" + endpoint
    for i in range(warmup):
        send(target, questions[i % len(questions)], timeout)
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as executor:
        futures = [
            executor.submit(send, target, questions[i % len(questions)], timeout)
            for i in range(count)
        ]
        results = [future.result() for future in futures]
    duration = time.perf_counter() - start
    return summarize(
        [r[0] for r in results],
        sum(r[1] for r in results),
        sum(r[2] for r in results),
        duration,
        clients,
        endpoint,
    )


def save(results, output):
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    stamp = f"{stamp}_{uuid4().hex}"
    base = output / stamp
    base.with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with base.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for key, label in (
        ("p95_seconds", "p95 latency (seconds)"),
        ("requests_per_second", "Requests per second"),
        ("error_rate", "Error rate"),
    ):
        fig, ax = plt.subplots()
        for endpoint in sorted({r["endpoint"] for r in results}):
            rows = sorted(
                (r for r in results if r["endpoint"] == endpoint),
                key=lambda r: r["clients"],
            )
            ax.plot(
                [r["clients"] for r in rows],
                [r[key] for r in rows],
                marker="o",
                label=endpoint,
            )
        ax.set_xlabel("Concurrent clients")
        ax.set_ylabel(label)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{stamp}_{key}.png")
        plt.close(fig)
    return base


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--endpoint", choices=("search", "answer", "both"), default="both"
    )
    parser.add_argument("--clients", type=positive, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=positive, default=20)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--questions", type=Path, default=Path("data/processed/test_queries.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("reports/load_test"))
    args = parser.parse_args()
    if args.timeout <= 0 or args.warmup < 0:
        parser.error("timeout must be positive and warmup nonnegative")
    questions = [
        json.loads(line)["question"]
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        parser.error("questions file must contain nonempty question strings")
    endpoints = ("search", "answer") if args.endpoint == "both" else (args.endpoint,)
    results = [
        run(
            args.url,
            questions,
            args.requests,
            args.warmup,
            clients,
            args.timeout,
            endpoint,
        )
        for endpoint in endpoints
        for clients in args.clients
    ]
    print(save(results, args.output))


if __name__ == "__main__":
    main()
