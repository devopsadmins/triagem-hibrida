"""Baixa o dataset Bitext de chamados de suporte (CDLA-Sharing-1.0) para data/."""
from pathlib import Path
import urllib.request

URL = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    "/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
DEST = Path(__file__).resolve().parent.parent / "data" / "bitext.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"já existe: {DEST}")
        return
    print(f"baixando {URL}")
    urllib.request.urlretrieve(URL, DEST)
    print(f"salvo em {DEST}")


if __name__ == "__main__":
    main()
