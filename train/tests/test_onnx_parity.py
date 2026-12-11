"""O modelo em ONNX precisa dar a mesma resposta que o modelo do scikit-learn."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train  # noqa: E402

TEXTS = [
    "i want to cancel my order",
    "where is my package",
    "i need a refund for the broken item",
    "how do i change my password",
    "send me the invoice for last month",
    "i want to talk to a human agent",
    "your service was great",
    "my card payment failed",
    "how long does shipping take to canada",
    "unsubscribe me from the newsletter",
    "i cannot log in to my account",
    "can i return this and get my money back",
]
LABELS = [
    "ORDER", "DELIVERY", "REFUND", "ACCOUNT", "INVOICE", "CONTACT",
    "FEEDBACK", "PAYMENT", "SHIPPING", "SUBSCRIPTION", "ACCOUNT", "REFUND",
]


def test_onnx_matches_sklearn(tmp_path: Path) -> None:
    df = pd.DataFrame({"text": TEXTS * 5, "category": LABELS * 5})
    pipe = train.build_pipeline().set_params(tfidf__min_df=1)
    pipe.fit(df["text"], df["category"])

    out = tmp_path / "m.onnx"
    train.export_onnx(pipe, out)
    sess = ort.InferenceSession(str(out))
    label, proba = sess.run(None, {"text": np.array(TEXTS, dtype=object).reshape(-1, 1)})

    assert list(label) == list(pipe.predict(TEXTS))
    np.testing.assert_allclose(proba, pipe.predict_proba(TEXTS), atol=1e-4)
