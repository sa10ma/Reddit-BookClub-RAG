# s06_prompting.py
import os
from s06_retrieve_context import LiteraturePipelineRetriever

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

_retriever = None
_retriever_key = None


def get_retriever(
    db_path="./chroma_db",
    collection_name="bluest_eye_rag",
    alpha=0.9,
    bm25_k1=1.5,
    bm25_b=0.75,
):
    """Caches a LiteraturePipelineRetriever instance for matching config keys."""
    global _retriever, _retriever_key
    key = (db_path, collection_name, alpha, bm25_k1, bm25_b)
    if _retriever is None or _retriever_key != key:
        _retriever = LiteraturePipelineRetriever(
            db_path=db_path,
            collection_name=collection_name,
            alpha=alpha,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
        _retriever_key = key
    return _retriever


def format_context(retrieved_chunks):
    """Formats retrieved chunks into a human-readable source block string for display."""
    formatted_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        chapter = chunk.get("chapter", "Unknown Chapter")
        chunk_type = chunk.get("type", "text")
        parent_id = chunk.get("parent_id", "")
        entities = chunk.get("entities", [])
        if isinstance(entities, list):
            entities_str = ", ".join(str(e) for e in entities) if entities else "None"
        else:
            entities_str = str(entities) if entities else "None"

        parent_line = f" | Parent: {parent_id}" if parent_id else ""
        block = (
            f"[Source {i} | Chapter: {chapter} | Type: {chunk_type}{parent_line}]\n"
            f"Entities: {entities_str}\n"
            f"Excerpt: \"{chunk['text']}\""
        )
        formatted_blocks.append(block)

    return "\n\n".join(formatted_blocks)


def build_strict_prompt(query, context_text):
    """Builds the strictly grounded prompt."""
    return f"""You are an expert literary assistant specializing in Toni Morrison's novel 'The Bluest Eye'.

Rules:
1. Ground your answer strictly in the provided context. Do not use outside knowledge or extrapolate beyond the text.
2. If the answer cannot be determined from the context, state: "The provided sources do not contain enough information to answer this question."
3. Output exactly two sections:
   Answer: [your grounded answer]
   Sources: [list the source numbers you used, e.g. Source 1, Source 2]

Question:
{query}

Context:
{context_text}
"""


def ask_llm(prompt):
    """
    Executes the LLM call via OpenRouter API.
    Falls back to a mock response if OPENROUTER_API_KEY is not set.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        print("\n[INFO] OPENROUTER_API_KEY not found in environment. Running in mock/offline mode.\n")
        return (
            "Answer: [Mock Mode] Set your OPENROUTER_API_KEY environment variable to generate live LLM responses.\n"
            "Sources: [Source 1]"
        )

    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


def answer_question(
    question,
    top_k=3,
    alpha=0.9,
    max_context_chunks=3,
    max_chunks_per_document=1,
    deduplicate_parents=True,
    word_budget=500,
    expand_to_parent=True,
):
    """
    End-to-end RAG pipeline function:
    1. Retrieves top hybrid child chunks (expanded to parent paragraphs if enabled).
    2. Deduplicates and budgets context via build_context().
    3. Builds strict prompt, calls LLM, and returns (answer, selected_chunks).
    """
    retriever = get_retriever(alpha=alpha)
    hits = retriever.search_hybrid(
        question,
        top_k=top_k,
        alpha=alpha,
        expand_to_parent=expand_to_parent,
    )

    if not hits:
        return "The provided sources do not contain enough information to answer this question.", []

    package = retriever.build_context(
        retrieved_chunks=hits,
        max_context_chunks=max_context_chunks,
        max_chunks_per_document=max_chunks_per_document,
        deduplicate_parents=deduplicate_parents,
        word_budget=word_budget,
    )

    selected_chunks = package["selected_chunks"]
    context_text = package["context_text"]

    if not context_text:
        return "The provided sources do not contain enough information to answer this question.", []

    prompt = build_strict_prompt(question, context_text)
    llm_response = ask_llm(prompt)
    return llm_response, selected_chunks


if __name__ == "__main__":
    test_query = "What does Pecola feel about her eyes?"

    answer, sources = answer_question(test_query, top_k=3, alpha=0.9)

    print("\n================ LLM RESPONSE ================")
    print(answer)
    print("==============================================")
    print("\nSelected Chunk IDs:", [s["chunk_id"] for s in sources])
    print("Selected Parent IDs:", [s.get("parent_id") for s in sources])
    print("Selected Chapters: ", [s["chapter"] for s in sources])