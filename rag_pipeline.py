
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from app.retriever import retrieve_documents

from config import (
    LLM_MODEL,
    OLLAMA_BASE_URL,
    TEMPERATURE,
)


# --------------------------------------------------
# 1. Initialize Ollama LLM
# --------------------------------------------------

def get_llm():

    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=TEMPERATURE
    )

    return llm


# --------------------------------------------------
# 2. Create RAG Prompt
# --------------------------------------------------

def get_rag_prompt():

    prompt = ChatPromptTemplate.from_template("""
You are an Insurance Information Assistant.

Your task is to answer insurance-related questions
using ONLY the information provided in the context.

Instructions:

1. Use only the provided document context.
2. Do not invent insurance rules, policies, or facts.
3. If the answer is not available in the context,
   clearly state that the document does not contain
   sufficient information.
4. Give clear, accurate, and understandable answers.
5. Do not include information from outside sources.

Context:
{context}

Question:
{question}

Answer:
""")

    return prompt


# --------------------------------------------------
# 3. Generate RAG Response
# --------------------------------------------------

def get_rag_response(question, k=None):

    # Step 1: Retrieve relevant documents
    documents = retrieve_documents(
        question,
        k=k
    )

    # Step 2: Handle empty retrieval results
    if not documents:

        return {
            "question": question,
            "answer": "No relevant information was found in the document.",
            "contexts": [],
            "retrieved_ids": [],
            "retrieved_documents": []
        }

    # Step 3: Prepare retrieved context
    contexts = [
        doc.page_content
        for doc in documents
    ]

    context = "\n\n".join(contexts)

    # Step 4: Extract retrieved chunk IDs
    retrieved_ids = [
        doc.metadata.get("chunk_id")
        for doc in documents
    ]

    # Step 5: Initialize LLM
    llm = get_llm()

    # Step 6: Create prompt
    prompt = get_rag_prompt()

    # Step 7: Create RAG chain
    chain = prompt | llm

    # Step 8: Generate answer
    response = chain.invoke({
        "context": context,
        "question": question
    })

    # Step 9: Extract generated answer
    answer = response.content

    # Step 10: Return complete RAG result
    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "retrieved_ids": retrieved_ids,
        "retrieved_documents": documents
    }


# --------------------------------------------------
# 4. Evaluation Function
# --------------------------------------------------

def run_rag(question, k=None):

    result = get_rag_response(
        question=question,
        k=k
    )

    return result


# --------------------------------------------------
# 5. Test RAG Pipeline
# --------------------------------------------------

if __name__ == "__main__":

    question = "What is IRDAI's vision for 2047?"

    result = run_rag(question)

    print("\n========== RAG RESULTS ==========")

    print("\nQUESTION:")
    print(result["question"])

    print("\nGENERATED ANSWER:")
    print(result["answer"])

    print("\nRETRIEVED CHUNK IDS:")
    print(result["retrieved_ids"])

    print("\nRETRIEVED CONTEXTS:")

    for index, context in enumerate(
        result["contexts"],
        start=1
    ):

        print(f"\nContext {index}:")
        print(context)

    print("\n================================")
