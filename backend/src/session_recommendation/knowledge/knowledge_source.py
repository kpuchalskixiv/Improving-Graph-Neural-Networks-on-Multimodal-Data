from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KnowledgeSource:
    """The first-pass run whose item embeddings the knowledge is extracted from."""

    dataset: str
    hidden_size: int
    source_run_id: str
