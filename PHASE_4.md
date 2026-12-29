# Phase 4 · Chunking and embeddings

Use **600 characters with 100 characters of configured overlap** as the initial chunking setting for the ten UNESCO short descriptions. It produced 11 chunks and ranked a chunk containing all expected answer evidence first for every question in this experiment. Overlap is a target for the recursive splitter and can vary at whitespace boundaries.

## Run locally

Run both commands from the repository root in the existing virtual environment.

```text
python -m src.retrieval_experiment
python -m pytest -q
```

The first run loads the public MiniLM model from Hugging Face and caches it under the ignored `models/huggingface/` directory. Later runs can use the populated cache with `HF_HUB_OFFLINE=1`. Embedding runs on CPU. The experiment keeps the vectors and scores in memory.

## Results

The experiment uses one question per site, with expected evidence checked against the original description. It ranks chunks by cosine similarity. A source hit retrieves a chunk from the expected site. An evidence hit retrieves a chunk from that site containing every expected phrase. Counts below are out of 10 questions. Evidence MRR is mean reciprocal rank of the first complete-evidence chunk, counting missing evidence as zero.

| Characters / overlap | Chunks | Length min / mean / max (characters) | Tokens min–max | Source hits @1 / @3 | Complete evidence available | Evidence hits @1 / @3 | Evidence MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 250 / 40 | 24 | 61 / 205.9 / 250 | 14–76 | 10 / 10 | 9 | 7 / 9 | 0.800 |
| 400 / 60 | 16 | 85 / 297.9 / 400 | 20–101 | 10 / 10 | 8 | 8 / 8 | 0.800 |
| **600 / 100** | **11** | **271 / 410.5 / 595** | **60–147** | **10 / 10** | **10** | **10 / 10** | **1.000** |

At 250/40, the Ellora question's clues about the cliff and the religions fell into separate chunks. At 400/60, that also happened to the Agra Fort question's clues about the buildings and the named audience hall. Moving a chunk boundary can separate evidence even as the nominal chunk size grows.

All 51 chunk vectors and all 10 query vectors had 384 finite components and a norm within `1e-5` of 1. Query inputs used 16–25 tokens. The longest chunk used 147 tokens, including special tokens, within MiniLM's 256-token input limit. The checks count tokens before embedding with truncation disabled. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

`python -m pytest -q` passed all 32 tests in 11.88 seconds with the model cache offline. The suite includes the Phase 3 checks, chunk coverage and metadata checks, vector validation, and a real-model CPU smoke test that covers the 256-token boundary. The existing LangChain text loader emitted one deprecation warning about `langchain-community`.

The benchmark covers ten manually written questions and this corpus of short descriptions. It supports an initial setting for Phase 5. Longer documents and questions that require evidence from several sites will need a separate comparison.
