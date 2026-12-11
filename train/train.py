"""Treina o classificador de categoria e exporta para ONNX.

Saídas em models/:
  classifier.onnx  modelo (entrada: texto, saídas: label e probabilities)
  labels.json      categorias, na ordem das colunas de probabilities
  split.json       ids do conjunto de teste, usados pelo eval/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from skl2onnx import to_onnx
from skl2onnx.common.data_types import StringTensorType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
# Padrão sem "(?u)": o tokenizador do ONNX Runtime usa re2, que não aceita essa flag.
TOKEN_PATTERN = r"\b\w\w+\b"


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["instruction", "category"])
    df = df.dropna().reset_index().rename(columns={"index": "id", "instruction": "text"})
    df["text"] = df["text"].str.lower()
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 1), min_df=2)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )


def export_onnx(pipe: Pipeline, out: Path) -> None:
    onx = to_onnx(
        pipe,
        initial_types=[("text", StringTensorType([None, 1]))],
        options={id(pipe.named_steps["clf"]): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    out.write_bytes(onx.SerializeToString())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "bitext.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load(args.data)
    train, test = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=df["category"]
    )

    pipe = build_pipeline()
    pipe.fit(train["text"], train["category"])
    pred = pipe.predict(test["text"])
    print(classification_report(test["category"], pred, digits=3))

    args.out.mkdir(parents=True, exist_ok=True)
    export_onnx(pipe, args.out / "classifier.onnx")
    labels = [str(c) for c in pipe.classes_]
    (args.out / "labels.json").write_text(json.dumps(labels, indent=2))
    (args.out / "split.json").write_text(json.dumps({"test_ids": test["id"].tolist()}))
    print(f"modelo salvo em {args.out / 'classifier.onnx'}")


if __name__ == "__main__":
    main()
