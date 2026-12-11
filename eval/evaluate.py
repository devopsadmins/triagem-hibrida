"""Compara os modos ml, llm e hybrid da API em acurácia, latência e custo.

Uso (com a API rodando):
  python eval/evaluate.py --url http://localhost:5080 --sample 300

Conjuntos:
  bitext  amostra do conjunto de teste do treino (texto parecido com o de treino)
  hard    eval/hard_cases.csv, escrito à mão: erros de digitação, português, assuntos misturados
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_sets(sample: int, seed: int) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(ROOT / "data" / "bitext.csv", usecols=["instruction", "category"])
    df = df.dropna().reset_index().rename(columns={"index": "id", "instruction": "text"})
    test_ids = set(json.loads((ROOT / "models" / "split.json").read_text())["test_ids"])
    bitext = df[df["id"].isin(test_ids)].sample(n=sample, random_state=seed)
    hard = pd.read_csv(ROOT / "eval" / "hard_cases.csv")
    return {"bitext": bitext[["text", "category"]], "hard": hard}


def run(client: httpx.Client, data: pd.DataFrame, mode: str) -> list[dict]:
    rows = []
    for text, expected in zip(data["text"], data["category"]):
        r = client.post("/triage", json={"text": text, "mode": mode})
        r.raise_for_status()
        rows.append({**r.json(), "expected": expected})
    return rows


def summarize(rows: list[dict], price_in: float, price_out: float) -> dict:
    n = len(rows)
    lat = sorted(r["latencyMs"] for r in rows)
    tok_in = sum(r["llmInputTokens"] for r in rows)
    tok_out = sum(r["llmOutputTokens"] for r in rows)
    cost = (tok_in * price_in + tok_out * price_out) / 1_000_000
    return {
        "n": n,
        "accuracy": sum(r["category"] == r["expected"] for r in rows) / n,
        "llm_calls_pct": sum(r["source"] == "llm" for r in rows) / n,
        "latency_ms_p50": statistics.median(lat),
        "latency_ms_p95": lat[int(0.95 * (n - 1))],
        "cost_per_1k_usd": cost / n * 1000,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5080")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--modes", default="ml,llm,hybrid")
    ap.add_argument("--price-in", type=float, default=4.0, help="US$ por 1M tokens de entrada do modelo usado")
    ap.add_argument("--price-out", type=float, default=20.0, help="US$ por 1M tokens de saída do modelo usado")
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=120) as client:
        llm = client.get("/health").json()["llm"]
        modes = [m for m in args.modes.split(",") if llm != "none" or m == "ml"]
        if len(modes) < len(args.modes.split(",")):
            print("Sem LLM configurado na API: rodando só o modo ml.")

        lines = [f"# Resultados ({date.today()}, LLM: {llm})", "",
                 "| conjunto | modo | n | acurácia | chamadas ao LLM | p50 ms | p95 ms | US$ / 1.000 chamados |",
                 "|---|---|---|---|---|---|---|---|"]
        for name, data in load_sets(args.sample, args.seed).items():
            for mode in modes:
                s = summarize(run(client, data, mode), args.price_in, args.price_out)
                lines.append(f"| {name} | {mode} | {s['n']} | {s['accuracy']:.1%} | {s['llm_calls_pct']:.0%} | "
                             f"{s['latency_ms_p50']:.1f} | {s['latency_ms_p95']:.1f} | {s['cost_per_1k_usd']:.2f} |")

    report = "\n".join(lines) + "\n"
    print(report)
    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    (out / f"results-{date.today()}.md").write_text(report)


if __name__ == "__main__":
    main()
