import numpy as np
import pytest

from src.embeddings import (
    EMBEDDING_DIMENSION,
    MAX_INPUT_TOKENS,
    create_embeddings,
    load_tokenizer,
    validate_input_lengths,
    validate_vectors,
)


@pytest.mark.parametrize(
    ("vectors", "count", "message"),
    [
        ([[1.0]], 1, "384 dimensions"),
        ([[0.0] * 384], 2, "2 vectors"),
        ([[float("nan")] + [0.0] * 383], 1, "finite"),
        ([[float("inf")] + [0.0] * 383], 1, "finite"),
        ([[0.0] * 384], 1, "unit length"),
    ],
)
def test_vector_validation_rejects_invalid_vectors(vectors, count, message):
    with pytest.raises(ValueError, match=message):
        validate_vectors(vectors, expected_count=count)


def test_minilm_real_model_smoke():
    model = create_embeddings()
    tokenizer = load_tokenizer()
    texts = ["A Buddhist cave sanctuary", "A granite temple tower"]
    query = "Which text describes a Buddhist cave?"
    assert len(validate_input_lengths(tokenizer, texts + [query])) == 3

    boundary_text = "word " * (MAX_INPUT_TOKENS - tokenizer.num_special_tokens_to_add())
    assert validate_input_lengths(tokenizer, [boundary_text]) == [MAX_INPUT_TOKENS]
    with pytest.raises(ValueError, match="MiniLM allows 256"):
        validate_input_lengths(tokenizer, [boundary_text + "word"])

    documents = validate_vectors(model.embed_documents(texts), expected_count=2)
    queries = validate_vectors([model.embed_query(query)], expected_count=1)
    assert documents.shape == (2, EMBEDDING_DIMENSION)
    assert queries.shape == (1, EMBEDDING_DIMENSION)
    assert np.argmax(queries @ documents.T) == 0
