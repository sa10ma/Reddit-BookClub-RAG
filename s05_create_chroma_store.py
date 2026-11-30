# s05_chroma.py
import json
from pathlib import Path
import chromadb
from s03_chunking import create_chunks
from s04_vector_representation import TextRetriever


def get_chroma_client(db_path="./chroma_db"):
    """Initializes and returns a persistent local ChromaDB client."""
    return chromadb.PersistentClient(path=db_path)


def populate_chroma_store(
    db_path="./chroma_db",
    collection_name="bluest_eye_rag",
    strategy="sentence",
    chunk_size=60,          # Used when strategy="fixed"
    max_words=70,           # Used when strategy="sentence"
    overlap=15,             # Used when strategy="fixed"
    overlap_sentences=1,    # Used when strategy="sentence"
    parent_start_index=1,
    extract_ner=True,
    reset_db=True,
    parents_output_path=None,
):
    """
    Runs the parent-child chunking pipeline, embeds child chunks via TextRetriever,
    stores child chunks + parent_id metadata in ChromaDB, and saves the parents lookup.
    """
    client = get_chroma_client(db_path)

    if reset_db:
        try:
            client.delete_collection(name=collection_name)
            print(f"Deleted existing collection '{collection_name}' to apply new chunking strategy.")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=collection_name)

    print("Generating parent-child chunks from preprocessing pipeline...")
    chunks, parents = create_chunks(
        strategy=strategy,
        chunk_size=chunk_size,
        overlap=overlap,
        max_words=max_words,
        overlap_sentences=overlap_sentences,
        parent_start_index=parent_start_index,
        extract_ner=extract_ner,
        return_parents=True,
    )

    if not chunks:
        print("No chunks found to store in ChromaDB.")
        return collection, parents

    # Save parent lookup so downstream retrieval can expand child hits to parent paragraphs
    if parents_output_path is None:
        parents_output_path = Path(db_path) / f"{collection_name}_parents.json"
    else:
        parents_output_path = Path(parents_output_path)

    parents_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(parents_output_path, "w", encoding="utf-8") as f:
        json.dump(parents, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(parents)} parent records to '{parents_output_path}'.")

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])

        # ChromaDB metadata requires primitive types (str, int, float, bool)
        meta = {
            "parent_id": chunk.get("parent_id", ""),
            "original_doc_id": chunk["original_doc_id"],
            "chapter": chunk["chapter"],
            "type": chunk["type"],
            "entities": ", ".join(chunk.get("entities", [])) if chunk.get("entities") else "",
        }
        metadatas.append(meta)

    print("Initializing vectorizer and encoding child chunks...")
    retriever = TextRetriever(chunks, parents=parents)
    embeddings = retriever.emb_matrix.tolist()

    print(f"Upserting {len(ids)} child chunks into ChromaDB collection '{collection_name}'...")
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Successfully stored {len(ids)} child chunks in ChromaDB!")
    return collection, parents


if __name__ == "__main__":
    col, parents_map = populate_chroma_store(
        collection_name="bluest_eye_rag",
        db_path="./chroma_db",
        strategy="sentence",
        chunk_size=60,
        overlap=15,
        max_words=70,
        overlap_sentences=1,
        parent_start_index=1,
        reset_db=True,
        extract_ner=True,
    )
    print(f"Total child items in collection: {col.count()} | Total parents: {len(parents_map)}")
    first_parent_id = next(iter(parents_map), None)
    if first_parent_id:
        print(f"\nSample parent ({first_parent_id}): {parents_map[first_parent_id]}")
        first_child = col.get(
            where={"parent_id": first_parent_id},
            limit=1,
            include=["documents", "metadatas"],
        )
        print(f"Sample child for {first_parent_id}: {first_child}")