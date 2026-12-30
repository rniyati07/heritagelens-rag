"""Load MiniLM on CPU and validate embedding inputs and outputs."""

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerBase


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
MAX_INPUT_TOKENS = 256
MODEL_CACHE = Path(__file__).resolve().parents[1] / "models" / "huggingface"


def create_embeddings() -> HuggingFaceEmbeddings:
    """Use the same normalized CPU model for document and query vectors."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        cache_folder=str(MODEL_CACHE),
        model_kwargs={"device": "cpu", "token": False, "revision": MODEL_REVISION},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_tokenizer() -> PreTrainedTokenizerBase:
    """Load the matching tokenizer from the cache after creating the model."""
    return AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, local_files_only=True
    )


def validate_input_lengths(
    tokenizer: PreTrainedTokenizerBase, texts: list[str]
) -> list[int]:
    """Count tokens including special tokens and catch inputs MiniLM would truncate."""
    tokenized = tokenizer(
        [text.replace("\n", " ") for text in texts],
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    for index, length in enumerate(lengths, start=1):
        if length > MAX_INPUT_TOKENS:
            raise ValueError(f"Input {index} has {length} tokens. MiniLM allows {MAX_INPUT_TOKENS}.")
    return lengths


def validate_vectors(vectors: list[list[float]], *, expected_count: int) -> np.ndarray:
    """Return a validated matrix whose dot products are cosine similarities."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.shape != (expected_count, EMBEDDING_DIMENSION):
        raise ValueError(f"Expected {expected_count} vectors of {EMBEDDING_DIMENSION} dimensions.")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding vectors must contain only finite values.")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Embedding vectors must have unit length.")
    return matrix
