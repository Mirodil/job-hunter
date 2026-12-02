# from frameworks.llamaindex.index import create_embedding
# from core.config import Settings
# from tools.job_search import load_job_documents

# settings = Settings()
# embed_model = create_embedding(settings)
# embedding = embed_model.get_text_embedding("Experience designing event-driven systems")
# print(len(embedding))


from tempfile import template

from llama_index.core import StorageContext, load_index_from_storage

from core.config import Settings
from frameworks.llamaindex.index import (
    create_embedding,
    create_profile_document,
    create_sentence_splitter,
    create_vector_store_index,
)
from frameworks.llamaindex.runner import create_llm
from tools.profile import load_profile_documents

settings = Settings()
profiles = load_profile_documents(settings.data_dir).documents

documents = create_profile_document(profiles)
nodes = create_sentence_splitter(documents)
embed_model = create_embedding(settings)

index_dir = settings.index_dir / "candidate"
if not index_dir.exists():
    index = create_vector_store_index(settings, nodes, embed_model=embed_model)
else:
    storage_context = StorageContext.from_defaults(
        persist_dir=str(index_dir),
    )
    index = load_index_from_storage(storage_context=storage_context, embed_model=embed_model)

# # rag example
# llm = create_llm(settings)
# query_engine = index.as_query_engine(llm=llm, similarity_top_k=4, verbose=True)

# response = query_engine.query(
#     "What evidence demonstrates experience designing large-scale event-driven systems?"
# )
# print(response)

# for sourse in response.source_nodes:
#     print(sourse.score)
#     print(sourse.node.metadata)
#     print(sourse.node.get_content())

# # rag with Query Transformations
from llama_index.core.llms import MessageRole
from llama_index.core.prompts import ChatPromptTemplate

llm = create_llm(settings)
question = "What evidence demonstrates experience designing large-scale event-driven systems?"

# Multi Query: Different Perspectives
prompt_perspectives = ChatPromptTemplate.from_messages(
    [
        (
            MessageRole.SYSTEM,
            "You are an AI language model assistant. Your task is to generate five "
            "different versions of the given user question to retrieve relevant documents "
            "from a vector database. By generating multiple perspectives on the user question, "
            "your goal is to help the user overcome some of the limitations of the distance-based "
            "similarity search. Provide these alternative questions separated by newlines.",
        ),
        (MessageRole.USER, "Original question: {question}"),
    ]
)

messages = prompt_perspectives.format_messages(question=question)

generate_response = llm.chat(messages)

generate_queries = generate_response.message.content.split("\n")
print(generate_queries)

# retrive docs
from frameworks.llamaindex.retrieval import retrieve_profile_results

docs = [
    doc
    for query in generate_queries
    for doc in retrieve_profile_results(index, query, similarity_top_k=2)
]
print(f"Retrieved docs: {len(docs)}")
# unique union
docs = list(set(docs))
print(f"Unique docs: {len(docs)}")

# RAG part
template = """Answer the following question based on this context:

{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_messages(
    [
        (MessageRole.USER, template),
    ]
)

messages = prompt.format_messages(context="\n".join(str(doc) for doc in docs), question=question)

response = llm.chat(messages)
print(response.message.content)
