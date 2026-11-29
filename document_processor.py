
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents():

    print("Loading IRDAI PDF...")

    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    if not documents:
        raise ValueError("No text found in the PDF.")

    print(f"Total pages loaded: {len(documents)}")

    return documents


def split_documents(documents):

    print("Splitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    # Assign stable IDs to every chunk
    for index, chunk in enumerate(chunks):

        page = chunk.metadata.get("page", 0)

        chunk_id = f"chunk_{page + 1:04d}_{index + 1:06d}"

        chunk.metadata["chunk_id"] = chunk_id

        chunk.metadata["source"] = "IRDAI.pdf"

    print(f"Total chunks created: {len(chunks)}")

    return chunks
