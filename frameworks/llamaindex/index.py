from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from core.config import Settings
from tools.profile import ProfileDocument


def create_profile_document(profiles: list[ProfileDocument]) -> list[Document]:
    """Convert a list of ProfileDocument objects into a list of LlamaIndex Document objects."""
    return [
        Document(
            text=profile.content,
            metadata={
                "source": profile.source,
                "kind": profile.kind,
                "content_hash": profile.content_hash,
            },
        )
        for profile in profiles
    ]


def create_embedding(settings: Settings) -> HuggingFaceEmbedding:
    """Create a HuggingFace embedding model based on the provided settings."""
    return HuggingFaceEmbedding(
        model_name=settings.embedding_model,
        device="cpu",
    )


def create_sentence_splitter(documents: list[Document]) -> list[BaseNode]:
    """Create sentence splitter and return nodes from documents."""
    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )

    nodes = splitter.get_nodes_from_documents(documents)
    return nodes


def create_vector_store_index(
    settings: Settings,
    nodes: list[BaseNode],
    embed_model: HuggingFaceEmbedding,
) -> VectorStoreIndex:
    """Create and persist a vector store index for the given nodes and embedding model."""

    index = VectorStoreIndex(
        nodes,
        embed_model=embed_model,
    )

    index_dir = settings.index_dir / "candidate"
    index.storage_context.persist(persist_dir=str(index_dir))

    return index
