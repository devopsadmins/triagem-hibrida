# Hybrid ticket triage: classic ML first, LLM only when needed

![Classic ML first, LLM only when the model is unsure](docs/cover.png)

A support ticket comes in. A small model trained in Python picks the category in under a millisecond, running inside a .NET API through ONNX. When that model is not sure, the API asks an LLM, which also writes a first reply to the customer.

The question this repo answers with numbers: **how much accuracy do you buy, and at what cost, by calling an LLM only for the hard tickets?**

```
ticket ──> .NET API ──> ONNX model (trained in Python)
                          │
                confidence >= threshold ──> answer (cost: zero)
                          │
                confidence <  threshold ──> LLM (Claude or local Ollama) ──> category + suggested reply
```

## Results

Measured with `eval/evaluate.py` on two sets:

- **bitext**: 300 tickets from the held-out test split. The text looks like the training data.
- **hard**: 40 tickets written by hand, with typos, mixed topics and Portuguese. The model never saw anything like them.

| set | mode | accuracy | LLM calls | p50 ms | p95 ms | US$ / 1,000 tickets |
|---|---|---|---|---|---|---|
| bitext | ml | 99.3% | 0% | 0.1 | 0.1 | 0.00 |
| bitext | llm | 96.7% | 100% | 1,438 | 2,380 | 3.17 |
| bitext | **hybrid** | **99.3%** | 3% | 0.1 | 0.1 | **0.10** |
| hard | ml | 35.0% | 0% | 0.1 | 0.1 | 0.00 |
| hard | llm | 92.5% | 100% | 1,455 | 2,480 | 3.44 |
| hard | **hybrid** | **85.0%** | 70% | 1,213 | 2,485 | **2.38** |

Run on 2026-12-11 with `claude-opus-5-5` at low effort, threshold 0.7, prices US$ 4 / 20 per 1M input / output tokens.

What the numbers say:

- **On normal traffic, the hybrid keeps the ML accuracy at 3% of the LLM cost.** Only 3% of the tickets went to the LLM, and latency stayed under a millisecond for the rest.
- **The LLM alone is worse than the small model on familiar text** (96.7% against 99.3%). The small model learned this dataset's labelling habits; the LLM only sees the category names.
- **On hard tickets, the hybrid goes from 35% to 85%** and spends 30% less than calling the LLM for everything. The gap to the LLM alone (92.5%) comes from tickets where the small model was wrong and confident at the same time, so the LLM was never asked. Raising the threshold buys part of that back, at a higher cost.

## Stack

| Part | Tech | Why |
|---|---|---|
| `train/` | Python, scikit-learn, skl2onnx | TF-IDF + logistic regression, exported to ONNX. A test checks that ONNX and scikit-learn give the same output |
| `src/Triagem.Api` | .NET 10, ASP.NET Core Minimal API, ONNX Runtime | Runs the Python-trained model in process, no Python at serving time |
| `src/Triagem.Api/Llm` | Anthropic C# SDK, Microsoft.Extensions.AI + OllamaSharp | Claude through the official SDK, or any `IChatClient` provider (local Ollama here) |
| `eval/` | Python, httpx | Accuracy, latency and cost for the three modes |
| `tests/` | xUnit, WebApplicationFactory | Routing logic with fakes, plus end-to-end tests with the real model |
| CI | GitHub Actions | Trains, runs both test suites and the ML-only eval on every push |

Dataset: [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0), 26.8k tickets in 11 categories. It is downloaded by a script and not stored in the repo.

## Run it

Requirements: Python 3.11+, .NET 10 SDK.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r train/requirements.txt
python train/download_data.py
python train/train.py
dotnet test
dotnet run --project src/Triagem.Api --urls http://localhost:5080
```

```bash
curl -s localhost:5080/triage -H 'content-type: application/json' \
  -d '{"text": "i was charged twice for the same order", "mode": "hybrid"}'
```

`mode` is `ml`, `llm` or `hybrid` (default).

### Turning on the LLM

With Claude (sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`):

```bash
Llm__Provider=Anthropic Llm__Model=claude-opus-5-5 dotnet run --project src/Triagem.Api --urls http://localhost:5080
```

The request uses low effort, since classification is a simple task, and server-side refusal fallback.

With a free local model through Ollama:

```bash
ollama pull llama3.2
Llm__Provider=Ollama Llm__Model=llama3.2 dotnet run --project src/Triagem.Api --urls http://localhost:5080
```

Then run the full comparison. Pass the prices of the model you used so the cost column is right:

```bash
python eval/evaluate.py --sample 300 --price-in 4 --price-out 20
```

The threshold is set with `Triage__Threshold` (default 0.7). Lower means fewer LLM calls and less cost, higher means more accuracy on hard tickets.

### Docker

```bash
docker compose up --build                                   # ML only
LLM_PROVIDER=Ollama LLM_MODEL=llama3.2 docker compose --profile ollama up --build
```

The image trains the model in a Python stage, builds the API in a .NET stage, and ships only the runtime, the API and the `.onnx` file.

## Next steps

- [ ] Plot accuracy and cost against the threshold, to pick it from data
- [ ] Try a stronger classic model (sentence embeddings + logistic regression) and see how many LLM calls it saves
- [ ] Cache LLM answers for repeated tickets

## License

MIT. The dataset has its own license (CDLA-Sharing-1.0).
