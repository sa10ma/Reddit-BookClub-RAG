# s06_retrieve_context.py
import json
from pathlib import Path
import numpy as np
from s04_vector_representation import TextRetriever
from s05_create_chroma_store import get_chroma_client


def load_parents_lookup(db_path="./chroma_db", collection_name="bluest_eye_rag", parents_path=None):
    """Loads the parent_id -> parent_record dictionary saved during ChromaDB creation."""
    if parents_path is None:
        parents_path = Path(db_path) / f"{collection_name}_parents.json"
    else:
        parents_path = Path(parents_path)

    if not parents_path.exists():
        return {}

    with open(parents_path, "r", encoding="utf-8") as f:
        return json.load(f)


class LiteraturePipelineRetriever:
    """
    Handles hybrid retrieval (BM25 + MiniLM Embeddings) and ChromaDB semantic search
    over child chunks, with parent-paragraph lookup and context assembly.
    """

    def __init__(
        self,
        db_path="./chroma_db",
        collection_name="bluest_eye_rag",
        parents=None,
        parents_path=None,
        embedding_model_name="all-MiniLM-L6-v2",
        alpha=0.9,
        bm25_k1=1.5,
        bm25_b=0.75,
    ):
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.alpha = alpha
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self.parents = (
            parents
            if parents is not None
            else load_parents_lookup(
                db_path=db_path,
                collection_name=collection_name,
                parents_path=parents_path,
            )
        )

        print("Connecting to ChromaDB and fetching stored child chunks...")
        self.chroma_client = get_chroma_client(db_path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name)

        stored_data = self.collection.get(include=["documents", "metadatas"])
        self.chunk_ids = stored_data.get("ids", [])
        self.chunk_texts = stored_data.get("documents", [])
        self.metadatas = stored_data.get("metadatas", [])

        if not self.chunk_texts:
            raise ValueError(
                f"No chunks found in ChromaDB collection '{collection_name}'! "
                "Run s05_create_chroma_store.py first."
            )

        print("Building lexical (BM25) and vector indices from stored child chunks...")
        self.retriever = TextRetriever(
            self.chunk_texts,
            embedding_model_name=self.embedding_model_name,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
        )

    def _resolve_text_and_entities(self, child_text, meta, expand_to_parent=True):
        """Resolves parent paragraph text/entities when expand_to_parent=True."""
        parent_id = meta.get("parent_id", "")
        parent_record = self.parents.get(parent_id, {}) if parent_id else {}

        parent_text = parent_record.get("text")
        resolved_text = parent_text if (expand_to_parent and parent_text) else child_text

        parent_entities = parent_record.get("entities")
        resolved_entities = parent_entities if parent_entities is not None else meta.get("entities", "")

        return resolved_text, resolved_entities

    def search_hybrid(self, query, top_k=3, alpha=None, expand_to_parent=True):
        """
        Executes hybrid search (BM25 + MiniLM) over child chunks using min-max normalization.
        """
        weight_alpha = self.alpha if alpha is None else alpha
        print(f"\nExecuting Hybrid Search for: '{query}' (alpha={weight_alpha})")

        scores = self.retriever.hybrid_scores(query, alpha=weight_alpha)
        ranked_indices = np.argsort(-scores)

        results = []
        for rank, idx in enumerate(ranked_indices[:top_k], start=1):
            meta = self.metadatas[idx] or {}
            child_text = self.chunk_texts[idx]
            resolved_text, resolved_entities = self._resolve_text_and_entities(
                child_text=child_text,
                meta=meta,
                expand_to_parent=expand_to_parent,
            )

            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "doc_id": meta.get("original_doc_id"),
                "parent_id": meta.get("parent_id", ""),
                "chunk_id": self.chunk_ids[idx],
                "chapter": meta.get("chapter"),
                "type": meta.get("type"),
                "entities": resolved_entities,
                "child_text": child_text,
                "text": resolved_text,
            })
        return results

    def search_chroma_semantic(self, query, top_k=3, expand_to_parent=True):
        """
        Executes dense semantic retrieval over child chunks directly via ChromaDB.
        """
        print(f"\nExecuting ChromaDB Semantic Search for: '{query}'")

        query_embedding = self.retriever.embedding_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        response = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        results = []
        for rank, (chunk_id, doc, meta, dist) in enumerate(
            zip(
                response["ids"][0],
                response["documents"][0],
                response["metadatas"][0],
                response["distances"][0],
            ),
            start=1,
        ):
            meta = meta or {}
            resolved_text, resolved_entities = self._resolve_text_and_entities(
                child_text=doc,
                meta=meta,
                expand_to_parent=expand_to_parent,
            )

            results.append({
                "rank": rank,
                "distance": float(dist),
                "chunk_id": chunk_id,
                "parent_id": meta.get("parent_id", ""),
                "doc_id": meta.get("original_doc_id"),
                "chapter": meta.get("chapter"),
                "type": meta.get("type"),
                "entities": resolved_entities,
                "child_text": doc,
                "text": resolved_text,
            })
        return results

    def build_context(
        self,
        retrieved_chunks,
        max_context_chunks=3,
        max_chunks_per_document=1,
        deduplicate_parents=True,
        word_budget=500,
        min_score_ratio=0.80,
        min_absolute_score=0.05,
    ):
        """
        Builds an LLM-ready context string from retrieved chunks.
        Accepts results from either search_hybrid() or search_chroma_semantic().
        """
        is_semantic = len(retrieved_chunks) > 0 and "distance" in retrieved_chunks[0]

        if is_semantic:
            candidates = sorted(retrieved_chunks, key=lambda x: x["distance"])
            best_score = candidates[0]["distance"] if candidates else 0.0
        else:
            candidates = sorted(retrieved_chunks, key=lambda x: x["score"], reverse=True)
            best_score = candidates[0]["score"] if candidates else 0.0

        selected_chunks = []
        seen_texts = set()
        seen_parents = set()
        per_document_counts = {}
        used_words = 0

        for chunk in candidates:
            if is_semantic:
                if chunk["distance"] > best_score + min_absolute_score:
                    continue
                if best_score >= 0 and chunk["distance"] > best_score + min_score_ratio:
                    continue
            else:
                score = chunk["score"]
                if score < min_absolute_score:
                    continue
                if best_score > 0 and score < best_score * min_score_ratio:
                    continue

            parent_id = chunk.get("parent_id", "")
            if deduplicate_parents and parent_id:
                if parent_id in seen_parents:
                    continue

            normalized = " ".join(chunk["text"].lower().split())
            if normalized in seen_texts:
                continue

            document_id = (
                chunk.get("doc_id")
                or chunk.get("original_doc_id")
                or chunk.get("document_id")
                or parent_id
                or chunk["chunk_id"]
            )
            doc_count = per_document_counts.get(document_id, 0)
            if doc_count >= max_chunks_per_document:
                continue

            chunk_words = len(chunk["text"].split())
            if used_words + chunk_words > word_budget:
                continue

            selected_chunks.append(chunk)
            seen_texts.add(normalized)
            if parent_id:
                seen_parents.add(parent_id)
            per_document_counts[document_id] = doc_count + 1
            used_words += chunk_words

            if len(selected_chunks) >= max_context_chunks:
                break

        blocks = []
        for position, chunk in enumerate(selected_chunks, start=1):
            parent_tag = f" | Parent: {chunk['parent_id']}" if chunk.get("parent_id") else ""
            blocks.append(
                f"[Source {position}] "
                f"Chapter: {chunk.get('chapter', 'Unknown')} | "
                f"Type: {chunk.get('type', 'Unknown')}{parent_tag}\n"
                f"{chunk['text']}"
            )

        context_text = "\n\n".join(blocks)

        return {
            "selected_chunks": selected_chunks,
            "context_text": context_text,
            "used_words": used_words,
            "num_sources": len(selected_chunks),
        }


if __name__ == "__main__":
    pipeline = LiteraturePipelineRetriever(alpha=0.9, bm25_k1=1.5, bm25_b=0.75)

    test_query = "What does Pecola feel about her eyes?"

    hybrid_results = pipeline.search_hybrid(test_query, top_k=2, expand_to_parent=True)
    print("\n--- Hybrid Search Results ---")
    for res in hybrid_results:
        print(
            f"Rank {res['rank']} (Score: {res['score']:.4f}) | "
            f"Chapter: {res['chapter']} ({res['type']}) | Parent: {res['parent_id']}"
        )
        print(f"Entities: {res['entities']}")
        print(f"Child Text: \"{res['child_text']}\"\n")
        print(f"Text: \"{res['text']}\"\n")

    package = pipeline.build_context(
        retrieved_chunks=hybrid_results,
        max_context_chunks=3,
        word_budget=500,
    )
    print("--- Built Context ---")
    print(package["context_text"])

    chroma_results = pipeline.search_chroma_semantic(test_query, top_k=2, expand_to_parent=True)
    print("\n--- ChromaDB Semantic Search Results ---")
    for res in chroma_results:
        print(
            f"Rank {res['rank']} (Distance: {res['distance']:.4f}) | "
            f"Chapter: {res['chapter']} ({res['type']}) | Parent: {res['parent_id']}"
        )
        print(f"Entities: {res['entities']}")
        print(f"Text: \"{res['text']}\"\n")
