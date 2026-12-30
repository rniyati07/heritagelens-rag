# RAG fundamentals through HeritageLens

## Retrieval-augmented generation

Retrieval-augmented generation (RAG) gives a language model evidence at query time. The retriever finds text related to a question, and the generation step uses that text to produce an answer. Updating the source collection changes the available evidence without retraining the model. This makes RAG suitable for tasks where the answer should point back to documents. [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

HeritageLens uses an extractive variant. Llama selects numbered evidence entries, and the application returns excerpts from those entries with verified source links. A general RAG system may synthesize or paraphrase its sources, which adds the separate task of checking every generated claim.

For a short document that fits in the model's context, putting the whole text in the prompt can be simpler. Use retrieval when many documents must be searched or the collection changes. Fine-tuning changes model behavior through training and can help with a task or response format. Tools can obtain live information or take actions. For example, an MCP tool could expose the HeritageLens retriever to another application. The current app searches its static descriptions through local Python calls.

## Documents, chunks, and metadata

An index starts with a defined corpus. HeritageLens takes English short descriptions from ten UNESCO records, cleans line wrapping and whitespace, and resolves each text file to its entry in the source manifest. The manifest preserves site IDs, names, URLs, and licensing. Stable chunk IDs and start positions let the application trace a passage to its source.

A **chunk** is the unit retrieved. Smaller chunks give precise matches and can lose context across boundaries. Larger chunks retain more context and can group unrelated details. Overlap repeats nearby text to reduce boundary losses. HeritageLens compared 250 characters with 40 overlap, 400 with 60, and 600 with 100. Its selected 600-character configuration with a 100-character overlap target produced 11 chunks. [Chunking code](../src/chunking.py) · [Development experiment](../src/retrieval_experiment.py)

Character lengths control splitting. Model input limits use **tokens**, which are units defined by the tokenizer. MiniLM's 256-token input limit is checked before embedding. [Embedding code](../src/embeddings.py) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Embeddings and vector retrieval

An **embedding** represents text as numbers in a fixed-dimensional vector. Texts with related meanings can be close even when they use different wording. HeritageLens embeds both document chunks and questions with the same MiniLM model, normalizes each 384-dimensional vector, and stores chunk vectors, text, and metadata in Chroma. Normalization means the vector's Euclidean length is one.

Chroma orders matches by cosine distance. For normalized vectors `u` and `v`, cosine similarity is the dot product `u · v`, and cosine distance is `1 − (u · v)`. A smaller distance ranks a chunk closer to the question. This rank measures proximity in the embedding space and offers no calibrated probability that the chunk answers a question. HeritageLens retrieves four chunks by default. A question about a named site's current facilities can retrieve the correct site even when the description only covers its history. [Chroma distance configuration](https://docs.trychroma.com/docs/collections/configure) · [Retriever](../src/retriever.py)

Keyword search is useful for exact names and rare terms. Dense embeddings can help with paraphrased queries. A hybrid system can combine the two, and a reranker can examine the initial shortlist in more detail. HeritageLens currently uses dense retrieval. Its persistent collection lets the app reopen the index across runs, with a fingerprint to detect changes to the corpus or embedding settings. [Indexing code](../src/indexing.py)

## How LangChain fits

| Stage | Component in HeritageLens |
|---|---|
| Load | `TextLoader` reads each UTF-8 file into a `Document` with text and metadata. |
| Split | `RecursiveCharacterTextSplitter` breaks documents into chunks. |
| Embed and store | `HuggingFaceEmbeddings` wraps MiniLM, and the Chroma client persists the results. |
| Retrieve | The project retriever embeds a question, queries Chroma, and returns ranked passages. |
| Augment and generate | `ChatPromptTemplate` formats the inputs, and `ChatOllama` returns structured evidence IDs. |

A LangChain chain connects components into a runnable sequence. HeritageLens uses the `|` operator to connect its prompt to the structured model call, then runs that chain with `invoke()`. The application validates the returned IDs and builds the final citations in Python. [Document loader](../src/document_loader.py) · [Prompt and model chain](../src/rag_pipeline.py)

## Prompting, grounding, and citations

The **prompt** contains the question and numbered evidence entries from retrieved chunks. Llama 3.2 returns a structured list of IDs. Python checks those IDs and assigns citations using the selected passages' source metadata. The instructions request an insufficient-context message when the evidence cannot answer all parts. Accurate citations establish where the excerpts came from, while the model's evidence selection determines whether those excerpts actually address the question. [RAG pipeline](../src/rag_pipeline.py)

**Grounding** means the response's claims are supported by the supplied evidence. With extractive answers, an exact-text check can verify that each returned excerpt occurs in a retrieved passage. Relevance and completeness require separate checks. A comparison can cite a true sentence from one site and still fail by omitting the second site's evidence. [Evaluation results](../evaluation/results.json)

Retrieved text and questions are treated as data in the prompt. Instructions embedded in a document can still influence a model, so ID validation constrains what the app can cite. For a shared or private corpus, enforce document permissions at retrieval and check where retrieved text is sent. HeritageLens processes a public corpus with a local model.

## Evaluation

| Measure | Question it answers |
|---|---|
| Retrieval hit at rank 1 | Is the first result from an expected site? |
| Evidence completeness at top four | Are all required facts available across the retrieved passages? |
| Answer correctness | Did the cited excerpts include the expected facts for the whole answerable question? |
| Relevance | Does each excerpt contribute expected evidence for the question? |
| Grounding and citation accuracy | Does the excerpt appear in the retrieved text for the UNESCO site it cites? |
| Abstention | Does the pipeline give its insufficient-context response when the question cannot be fully answered? |
| Response time | How long does a call take, including retrieval and model inference? |

In the final benchmark all 17 answerable questions retrieved the evidence they needed, while 16 produced complete answers. This separates a successful retrieval step from an evidence selection error. Use the [main README](../README.md) for the results summary and the [reproducibility audit](../evaluation/review.json) for the scoring rules, retries, and limitations.

To see the effect of `k`, use the existing index to run the same comparison twice, once with `--top-k 1` and once with `--top-k 4` on `python -m src.retriever`. Check whether both sites are present before evaluating the model's answer. To compare chunk sizes on the same corpus, run `python -m src.retrieval_experiment`.
