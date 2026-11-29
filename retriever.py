
from app.vector_store import load_vector_store

from config import TOP_K


def get_retriever(k=None):

    vectorstore = load_vector_store()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k or TOP_K
        }
    )

    return retriever


def retrieve_documents(question, k=None):

    retriever = get_retriever(k)

    documents = retriever.invoke(question)

    return documents
