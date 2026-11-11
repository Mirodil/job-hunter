"""Retrieval utilities for LlamaIndex framework."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from core.config import Settings
from core.models.job import JobAnalysis
from frameworks.llamaindex.index import create_embedding


@dataclass
class RetrievalProfileResult:
    requirement: str
    source: str
    excerpt: str
    score: float
    document_kind: str
    hash: str

    def __hash__(self):
        return hash(self.hash)


RequirementCategory = Literal[
    "required",
    "preferred",
    "experience",
    "leadership",
]


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    source: str
    excerpt: str
    document_kind: str


@dataclass(frozen=True)
class EvidenceMatch:
    evidence_id: str
    score: float


@dataclass(frozen=True)
class RequirementRetrieval:
    requirement: str
    category: RequirementCategory
    matches: list[EvidenceMatch]


@dataclass(frozen=True)
class JobEvidence:
    evidence: dict[str, EvidenceRecord]
    requirements: list[RequirementRetrieval]


def retrieve_profile_results(
        index: VectorStoreIndex,
        query: str,
        similarity_top_k: int = 4) -> list[RetrievalProfileResult]:
    """Retrieve relevant documents from the index based on the query."""
    retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    results = retriever.retrieve(query)

    retrieval_results = [
        RetrievalProfileResult(
            requirement=query,
            source=node.node.metadata.get("source", ""),
            excerpt=node.node.get_content(),
            score=node.score or 0.0,
            document_kind=node.node.metadata.get("kind", ""),
            hash=node.node_id,
        )
        for node in results
    ]

    return retrieval_results


def retrieve_job_evidence(
    index: VectorStoreIndex,
    analysis: JobAnalysis,
) -> JobEvidence:
    categories = (
        ("required", analysis.required_skills),
        ("preferred", analysis.preferred_skills),
        ("experience", analysis.experience_requirements),
        ("leadership", analysis.leadership_expectations),
    )

    evidence: dict[str, EvidenceRecord] = {}
    requirements: list[RequirementRetrieval] = []

    for category, requirement_values in categories:
        for requirement in requirement_values:
            matches: list[EvidenceMatch] = []
            seen_ids: set[str] = set()

            for result in retrieve_profile_results(index, requirement):
                evidence_id = sha256(f"{result.source}\x1f{result.excerpt}".encode()).hexdigest()[
                    :16
                ]

                evidence.setdefault(
                    evidence_id,
                    EvidenceRecord(
                        evidence_id=evidence_id,
                        source=result.source,
                        excerpt=result.excerpt,
                        document_kind=result.document_kind,
                    ),
                )

                if evidence_id not in seen_ids:
                    matches.append(
                        EvidenceMatch(
                            evidence_id=evidence_id,
                            score=result.score,
                        )
                    )
                    seen_ids.add(evidence_id)

            requirements.append(
                RequirementRetrieval(
                    requirement=requirement,
                    category=category,
                    matches=matches,
                )
            )

    return JobEvidence(
        evidence=evidence,
        requirements=requirements,
    )


def load_index_and_embedding(settings: Settings) -> tuple[VectorStoreIndex, HuggingFaceEmbedding]:
    embed_model = create_embedding(settings)
    index_dir = settings.index_dir / "candidate"
    storage_context = StorageContext.from_defaults(persist_dir=str(index_dir))
    index = load_index_from_storage(
        storage_context,
        embed_model=embed_model,
    )

    return index, embed_model
