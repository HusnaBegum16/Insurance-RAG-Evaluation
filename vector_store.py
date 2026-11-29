
import os

from langchain_community.vectorstores import FAISS

from app.embeddings import get_embeddings

from config import FAISS_PATH


def create_vector_store(chunks):

    print("Creating FAISS vector database...")

    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    os.makedirs(FAISS_PATH, exist_ok=True)

    vectorstore.save_local(FAISS_PATH)

    print("FAISS database saved successfully.")

    return vectorstore


def load_vector_store():

    if not os.path.exists(
        os.path.join(FAISS_PATH, "index.faiss")
    ):
        raise FileNotFoundError(
            "FAISS index not found. Run python main.py first."
        )

    embeddings = get_embeddings()

    vectorstore = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore
