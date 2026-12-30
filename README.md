# HeritageLens

HeritageLens is a local question-answering app for Indian UNESCO World Heritage sites. Visitors and students can ask questions in English, read excerpts from official descriptions, and follow each citation to its source.

## Problem and objectives

Finding a specific fact or comparing two sites can mean reading several separate property descriptions. HeritageLens uses retrieval-augmented generation (RAG) to find relevant evidence across a small, curated collection. The project aims to demonstrate semantic retrieval, traceable answers, and how to measure failures when evidence is missing or an answer leaves part of a question unresolved.

## Features and stack

- **Streamlit chat** with suggested questions, source links, and expandable retrieved passages.
- **Semantic search** over 10 English UNESCO descriptions and 11 indexed chunks. LangChain handles document loading and chunking. MiniLM creates 384-dimensional vectors on CPU, and Chroma persists the vectors and source metadata.
- **Evidence selection** with Llama 3.2 3B through local Ollama. The model selects evidence IDs, and Python validates those IDs and assembles verbatim excerpts with citations. The pipeline can respond that the retrieved evidence is insufficient.
- **Reproducible evaluation** with a CLI, a fixed question set, raw model responses, and a Pytest suite.

The reference environment uses Python **3.13.3**, Streamlit **1.69.0**, ChromaDB **1.5.9**, LangChain Core **1.9.8**, LangChain Hugging Face **1.3.0**, LangChain Ollama **1.2.0**, Sentence Transformers **6.3.0**, and Pytest **9.2.0**. See [requirements.txt](requirements.txt) for all Python dependency pins. Ollama is installed separately. The MiniLM revision is pinned in [embeddings.py](src/embeddings.py), and the evaluated Ollama model digest is recorded in the [evaluation results](evaluation/results.json).

## Architecture

```mermaid
%%{init: {
    "theme": "neutral",
    "themeVariables": {
        "fontSize": "18px",
        "fontFamily": "Arial, sans-serif"
    },
    "flowchart": {
        "nodeSpacing": 25,
        "rankSpacing": 30,
        "curve": "linear",
        "padding": 12
    }
}}%%

flowchart TB

    subgraph Build["01. Document Indexing"]
        direction LR
        Raw["UNESCO<br/>Descriptions"] --> Clean["Clean and Load<br/>Documents"]
        CSV["Source<br/>Manifest"] --> Clean
        Clean --> Chunks["Chunking and<br/>Metadata"]
        Chunks --> EmbedDocs["MiniLM<br/>Embeddings"]
        EmbedDocs --> Store[("Persistent<br/>Chroma Index")]
    end

    subgraph Query["02. Question Answering"]
        direction LR
        User["Streamlit / CLI<br/>Question"] --> EmbedQuery["MiniLM<br/>Query Embedding"]
        EmbedQuery --> Search["Retrieve Top 4<br/>Cosine Distance"]
        Search --> Prompt["Question and<br/>Evidence IDs"]
        Prompt --> Llama["Llama 3.2<br/>Evidence Selection"]
        Llama --> Validate["Validate<br/>Evidence IDs"]

        Validate -->|"Valid"| Answer["Cited Excerpts"]
        Validate -->|"Empty"| Abstain["Insufficient Context"]
        Validate -->|"Invalid"| Invalid["Selection Error"]
    end

    Build -->|"Indexed knowledge base"| Query

    style Build fill:none,stroke:#888888,stroke-width:1.5px
    style Query fill:none,stroke:#888888,stroke-width:1.5px
    linkStyle default stroke-width:1.5px
```

The app opens the collection matching the current documents, metadata, and embedding settings. Re-running the indexing command reuses a complete matching collection. Read the [RAG fundamentals](docs/rag_fundamentals.md) for the design choices behind each stage.

### Repository layout

| Location | Contents |
|---|---|
| [app.py](app.py), [.streamlit/](.streamlit/) | Chat interface and configuration |
| [src/](src/) | Preprocessing, indexing, retrieval, evidence selection, and experiment commands |
| [data/](data/) | Original and cleaned descriptions, source manifest, and licensing |
| [evaluation/](evaluation/) | Fixed questions, runner, baseline, results, and audit |
| [tests/](tests/) | Data, embedding, persistence, pipeline, scoring, and UI tests |
| [docs/](docs/) | RAG fundamentals and their application to HeritageLens |

## Run locally

Run these commands from the repository root. Use Python 3.13 and install the Ollama application. The example uses Windows PowerShell and calls the virtual environment interpreter directly. On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`. [Ollama installation](https://ollama.com/download)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama list
```

Keep Ollama running at `http://localhost:11434`. On Windows, open the Ollama desktop app, or run `ollama serve` in a separate terminal if the service is stopped. First-time setup downloads dependencies and the models. [Ollama quickstart](https://docs.ollama.com/quickstart)

The cleaned corpus is included. If you edit the raw descriptions, run `.\.venv\Scripts\python.exe -m src.preprocess` before indexing.

```powershell
.\.venv\Scripts\python.exe -m src.indexing
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Indexing creates `chroma_db/` and caches MiniLM under `models/huggingface/`. Both paths are Git-ignored. On the supplied corpus, the index should report 11 chunks.

### CLI and verification

```powershell
.\.venv\Scripts\python.exe -m src.rag_pipeline "What material was used to build the Taj Mahal?"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.run --output evaluation/reproduction.json
```

The evaluator uses the default index, MiniLM cache, and running Ollama service. Choose an unused output filename for each run. If the app reports a missing or stale index, rerun `src.indexing` and reopen the app. If Ollama is unreachable, check that the service is running and `ollama list` contains `llama3.2:3b`.

## Dataset and attribution

The corpus contains 10 English short descriptions from the UNESCO World Heritage Centre's *World Heritage List*, published through UNESCO DataHub as dataset `whc001`. The originals and cleaned copies carry **CC BY-SA 4.0**. The cleaned copies standardize whitespace and remove standalone license notices where present. Retain attribution and license links, disclose changes, and share adaptations under the same license. [Dataset](https://data.unesco.org/explore/dataset/whc001/analyze?flg=en-us) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Attribution details](data/README.md) · [Site IDs and source URLs](data/sources.csv)

## Sample questions and recorded responses

The answers below are from the [saved evaluation run](evaluation/results.json). Numbered links reproduce the sources attached to those responses.

**What two forms of visual art at Ajanta are described as masterpieces of Buddhist religious art?**

> “The paintings and sculptures of Ajanta, considered masterpieces of Buddhist religious art, have had a considerable artistic influence.” [1]

[1. Ajanta Caves](https://whc.unesco.org/en/list/242/)

**Compare the length of Agra Fort's enclosure walls with the distance over which the Ellora caves extend.**

> “This powerful fortress of red sandstone encompasses, within its 2.5-km-long enclosure walls, the imperial city of the Mughal rulers.” [1]
>
> “These 34 monasteries and temples, extending over more than 2 km, were dug side by side in the wall of a high basalt cliff, not far from Aurangabad, in Maharashtra.” [2]

[1. Agra Fort](https://whc.unesco.org/en/list/251/) · [2. Ellora Caves](https://whc.unesco.org/en/list/243/)

**What are the current wheelchair-accessible entrances at Mahabalipuram?**

> The retrieved UNESCO descriptions do not provide enough information to answer this question.

## Evaluation and limitations

The benchmark includes 10 factual questions, four paraphrases, three multi-site comparisons, and three unsupported or partially unsupported questions. Relevance uses expected evidence phrases, and grounding and citation checks apply to excerpts the system actually returned. [Question set](evaluation/questions.jsonl) · [Baseline](evaluation/baseline.json) · [Final results](evaluation/results.json) · [Scoring and reproducibility audit](evaluation/review.json)

| Metric | Baseline | Final |
|---|---:|---:|
| All expected sites and required evidence in the top four | 17/17 | 17/17 |
| Fully correct answers on answerable questions | 15/17 | 16/17 |
| Relevant excerpts | 21/26 | 22/25 |
| Grounded and correctly cited excerpts | 26/26 | 25/25 |
| Correct abstentions | 2/3 | 2/3 |
| Local latency, median / p95 | 16.26 s / 20.01 s | 21.33 s / 41.38 s |

In the final run, the first result came from an expected site for all 17 answerable questions. Answer correctness by group was 10/10 factual, 4/4 paraphrased, and 2/3 multi-site.

The final run omitted Mahabalipuram's dates in a comparison even though retrieval supplied them. A partly unsupported Taj Mahal question returned the construction dates alone, falling short of the intended all-parts abstention policy. The audit retains three interrupted attempts, and the table uses the completed retries. Local latency varies with hardware, model load, and cache state.

The knowledge base is limited to the ten English descriptions, and the chat answers each question independently. The same question set guided the prompt revision and measured the result. Future work includes a separate holdout benchmark, stronger checks for complete multi-site evidence and partial support, and broader coverage using additional licensed descriptions.
