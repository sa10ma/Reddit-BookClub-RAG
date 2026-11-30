# vectorization.py
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def tokenize(text):
    """Tokenizes text into lowercase alphanumeric words for BM25.
    Scans the text from left to right and returns a list of every matching substring, 
    automatically throwing away punctuation, spaces, and symbols 
    (like commas, periods, dashes, and apostrophes)."""

    return re.findall(r"[a-z0-9]+", text.lower())


class TextRetriever:
    """
    Encapsulates TF-IDF, BM25, dense embeddings, and Hybrid Retrieval
    over child chunks while preserving parent-child links and metadata.
    """

    def __init__(
        self,
        chunks,
        parents=None,
        embedding_model_name="all-MiniLM-L6-v2",
        bm25_k1=1.5,
        bm25_b=0.75,
    ):
        """
        Parameters:
        - chunks: list of chunk dicts (or list of plain strings for backward compatibility)
        - parents: optional dict mapping parent_id -> parent dict (from create_chunks(..., return_parents=True))
        """
        if chunks and isinstance(chunks[0], dict):
            self.chunks = chunks
            self.corpus_texts = [c.get("text", "") for c in chunks]
        else:
            self.chunks = [{"chunk_id": f"chunk_{i+1}", "text": t} for i, t in enumerate(chunks)]
            self.corpus_texts = list(chunks)

        self.parents = parents or {}

        # 1. Initialize TF-IDF over child chunk texts
        print("Initializing TF-IDF vectorizer...")
        self.tfidf_vectorizer = TfidfVectorizer().fit(self.corpus_texts)
        self.tfidf_matrix = self.tfidf_vectorizer.transform(self.corpus_texts)

        # 2. Initialize BM25 over child chunk texts
        print("Initializing BM25 index...")
        tokenized_corpus = [tokenize(doc) for doc in self.corpus_texts]
        self.bm25_index = BM25Okapi(tokenized_corpus, k1=bm25_k1, b=bm25_b)

        # 3. Initialize Sentence Transformer and encode child chunks
        print(f"Loading embedding model ({embedding_model_name})...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.emb_matrix = self.embedding_model.encode(
            self.corpus_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    # -------------------------------------------------------------------
    # 1. TF-IDF Scoring Function
    # -------------------------------------------------------------------
    def tfidf_scores(self, query):
        """Computes TF-IDF cosine similarity scores across child chunks."""
        q_vec = self.tfidf_vectorizer.transform([query])
        return cosine_similarity(q_vec, self.tfidf_matrix).flatten()

    # -------------------------------------------------------------------
    # 2. BM25 Scoring Function
    # -------------------------------------------------------------------
    def bm25_scores(self, query):
        """Computes BM25 lexical scores across child chunks."""
        q_tokens = tokenize(query)
        return np.array(self.bm25_index.get_scores(q_tokens), dtype=float)

    # -------------------------------------------------------------------
    # 3. Dense Embedding Scoring Function
    # -------------------------------------------------------------------
    def embedding_scores(self, query):
        """Computes dense vector semantic similarity across child chunks."""
        q_emb = self.embedding_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        return cosine_similarity(q_emb, self.emb_matrix).flatten()

    # -------------------------------------------------------------------
    # Helper: Min-Max Normalization
    # -------------------------------------------------------------------
    @staticmethod
    def _min_max(scores):
        """Rescales scores between 0 and 1 per query."""
        scores = np.asarray(scores, dtype=float)
        span = scores.max() - scores.min()
        return np.zeros_like(scores) if span == 0 else (scores - scores.min()) / span

    # -------------------------------------------------------------------
    # 4. Hybrid Scoring Function
    # -------------------------------------------------------------------
    def hybrid_scores(self, query, alpha=0.9):
        """
        Computes weighted hybrid scores combining normalized embeddings and BM25:
        hybrid = alpha * norm(embeddings) + (1 - alpha) * norm(bm25)
        """
        norm_emb = self._min_max(self.embedding_scores(query))
        norm_bm25 = self._min_max(self.bm25_scores(query))
        return alpha * norm_emb + (1 - alpha) * norm_bm25

    # -------------------------------------------------------------------
    # 5. Top-K Retrieval with Parent Expansion & Deduplication
    # -------------------------------------------------------------------
    def retrieve(
        self,
        query,
        method="hybrid",
        top_k=5,
        alpha=0.9,
        expand_to_parent=True,
        deduplicate_parents=True,
        entity_filter=None,
    ):
        """
        Retrieves top-k child chunks using 'hybrid', 'embedding', 'bm25', or 'tfidf',
        optionally expanding to full parent paragraphs and deduplicating parents.
        """
        score_fns = {
            "hybrid": lambda q: self.hybrid_scores(q, alpha=alpha),
            "embedding": self.embedding_scores,
            "bm25": self.bm25_scores,
            "tfidf": self.tfidf_scores,
        }
        if method not in score_fns:
            raise ValueError(f"Unknown method '{method}'. Choose from: {list(score_fns.keys())}")

        scores = score_fns[method](query)
        ranked_indices = np.argsort(scores)[::-1]

        entity_filter_lower = entity_filter.lower().strip() if entity_filter else None
        results = []
        seen_parents = set()

        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            chunk_entities = chunk.get("entities", [])

            if entity_filter_lower:
                matched = any(entity_filter_lower in str(e).lower() for e in chunk_entities)
                if not matched:
                    continue

            parent_id = chunk.get("parent_id")
            if expand_to_parent and deduplicate_parents and parent_id:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)

            parent_record = self.parents.get(parent_id, {}) if parent_id else {}
            result_item = {
                "score": float(scores[int(idx)]),
                "chunk_id": chunk.get("chunk_id"),
                "parent_id": parent_id,
                "chapter": chunk.get("chapter"),
                "type": chunk.get("type"),
                "child_text": chunk.get("text"),
                "text": parent_record.get("text", chunk.get("text")) if expand_to_parent else chunk.get("text"),
                "entities": parent_record.get("entities", chunk_entities),
            }
            results.append(result_item)

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":
    sample_chunks = [
        {
            "chunk_id": "chunk_1",
            "parent_id": "parent_1",
            "chapter": "Prologue",
            "type": "summary",
            "text": "Claudia and Frieda plant marigold seeds hoping Pecola's baby will survive.",
            "entities": ["Claudia", "Frieda", "Pecola"],
        },
        {
            "chunk_id": "chunk_2",
            "parent_id": "parent_1",
            "chapter": "Prologue",
            "type": "summary",
            "text": "The narrator reflects on how the seeds failed to grow in the soil.",
            "entities": ["Claudia", "Frieda", "Pecola"],
        },
        {
            "chunk_id": "chunk_3",
            "parent_id": "parent_2",
            "chapter": "Autumn",
            "type": "analysis",
            "text": "The Dick-and-Jane primer contrasts with fractured family life.",
            "entities": ["Jane"],
        },
    ]
    sample_parents = {
        "parent_1": {
            "parent_id": "parent_1",
            "chapter": "Prologue",
            "type": "summary",
            "text": "Claudia and Frieda plant marigold seeds hoping Pecola's baby will survive. The narrator reflects on how the seeds failed to grow in the soil.",
            "entities": ["Claudia", "Frieda", "Pecola"],
        },
        "parent_2": {
            "parent_id": "parent_2",
            "chapter": "Autumn",
            "type": "analysis",
            "text": "The Dick-and-Jane primer contrasts with fractured family life.",
            "entities": ["Jane"],
        },
    }

    retriever = TextRetriever(sample_chunks, parents=sample_parents)
    hits = retriever.retrieve("Why didn't the marigold seeds grow?",deduplicate_parents=False, expand_to_parent=False, method="hybrid", top_k=3)
    for hit in hits:
        print(f"[{hit['chunk_id']} -> {hit['parent_id']}] score={hit['score']:.3f} | entities={hit['entities']}")
        print(f"  Context: {hit['text']}")