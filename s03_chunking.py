# 03_chunking.py
import re
import spacy

# Lazy load spaCy English language model only if NER is enabled
nlp = None

def get_spacy_model():
    global nlp
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            import os
            os.system("python -m spacy download en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
    return nlp

from s02_preprocessing import preprocess_documents


# -------------------------------------------------------------------
# NER Extraction Function (Optional - All Entity Types)
# -------------------------------------------------------------------
NOISY_LABELS = {"CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY"}

def extract_entities(text):
    model = get_spacy_model()
    doc = model(text)
    entities = set()
    for ent in doc.ents:
        if ent.label_ in NOISY_LABELS:
            continue
        cleaned = re.sub(r"\s+", " ", ent.text).strip()
        cleaned = re.sub(r"(?i)'s$", "", cleaned).strip()
        if len(cleaned) > 1:
            entities.add(cleaned)
    return sorted(entities)


# -------------------------------------------------------------------
# Helper: Split Text into Sentences with Normal Regex (Keeps \n\n)
# -------------------------------------------------------------------
def split_sentences_regex(text):
    """
    Splits text into sentences using standard regex without collapsing
    paragraph breaks (\n\n) into single spaces.
    """
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]


# -------------------------------------------------------------------
# Strategy 1: Word-Based Fixed Size Chunker
# -------------------------------------------------------------------
def chunk_fixed(text, chunk_size=50, overlap=10):
    """
    Splits text into fixed-size chunks based on word count with a word overlap.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")
        
    words = text.split()
    chunks = []
    start = 0
    
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        
        if end >= len(words):
            break
            
        start += chunk_size - overlap
        
    return chunks


# -------------------------------------------------------------------
# Strategy 2: Parent-Child Sliding Sentence Chunker (Across Paragraphs)
# -------------------------------------------------------------------
def chunk_parent_child_sentences(
    doc_text,
    doc_id,
    chapter,
    doc_type,
    max_words=300,
    overlap_sentences=1,
    parent_start_index=1,
    extract_ner=False,
):
    """
    Treats each paragraph (\n\n) in a document as a parent chunk, and builds
    sentence-level sliding-window child chunks that can span across paragraphs.
    Each child chunk's `parent_id` is set to the parent of its FIRST sentence,
    and child chunks inherit entities extracted from their parent paragraph.
    """
    paragraphs = [p.strip() for p in doc_text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [], {}

    parents_lookup = {}
    tagged_sentences = []  # List of tuples: (sentence_text, parent_id)

    for offset, para in enumerate(paragraphs):
        parent_id = f"parent_{parent_start_index + offset}"
        parent_record = {
            "parent_id": parent_id,
            "original_doc_id": doc_id,
            "chapter": chapter,
            "type": doc_type,
            "text": para,
        }
        if extract_ner:
            parent_record["entities"] = extract_entities(para)

        parents_lookup[parent_id] = parent_record

        sentences = split_sentences_regex(para)
        if not sentences:
            sentences = [para]

        for sent in sentences:
            tagged_sentences.append((sent, parent_id))

    if not tagged_sentences:
        return [], parents_lookup

    child_windows = []  # List of tuples: (child_text, primary_parent_id)
    i = 0

    while i < len(tagged_sentences):
        current_sents = []
        words_count = 0
        j = i

        while j < len(tagged_sentences):
            sent_text, _ = tagged_sentences[j]
            sentence_words = len(sent_text.split())

            # If even the very first sentence in the window exceeds max_words, take it
            if not current_sents and sentence_words > max_words:
                current_sents.append(tagged_sentences[j])
                j += 1
                break

            # Stop before exceeding the word cap
            if current_sents and (words_count + sentence_words > max_words):
                break

            current_sents.append(tagged_sentences[j])
            words_count += sentence_words
            j += 1

        child_text = " ".join(s for s, _ in current_sents)
        # Standard parent assignment: parent of the FIRST sentence in the chunk
        primary_parent_id = current_sents[0][1]
        child_windows.append((child_text, primary_parent_id))

        if j >= len(tagged_sentences):
            break

        advance = max(1, len(current_sents) - overlap_sentences)
        i += min(advance, len(current_sents))

    return child_windows, parents_lookup


# -------------------------------------------------------------------
# Main Pipeline Function with Optional NER
# -------------------------------------------------------------------
def create_chunks(
    strategy="sentence",
    chunk_size=50,
    overlap=10,
    max_words=50,
    overlap_sentences=1,
    parent_start_index=1,
    extract_ner=False,
    return_parents=False,
):
    """
    Loads preprocessed documents, splits them into chunks, and optionally
    extracts entities via spaCy NER on parent paragraphs (inherited by children).

    Parameters:
    - strategy: 'fixed' or 'sentence' (parent-child sentence chunking across paragraphs)
    - chunk_size: Fixed chunk word count (when strategy='fixed')
    - overlap: Fixed chunk word overlap (when strategy='fixed')
    - max_words: Max words per sentence-window child chunk (when strategy='sentence')
    - overlap_sentences: Number of overlapping sentences between child windows
    - parent_start_index: Starting index for global parent IDs
    - extract_ner: Boolean (True/False) to toggle parent-level entity extraction
    - return_parents: If True, returns (all_chunks, parents_by_id)
    """
    preprocessed_docs = preprocess_documents()
    all_chunks = []
    all_parents = {}
    chunk_counter = 1
    parent_counter = parent_start_index

    for doc in preprocessed_docs:
        text = doc.get("text", "")
        if not text:
            continue

        doc_id = doc.get("id", f"doc_{chunk_counter}")
        chapter = doc.get("chapter", "Unknown Chapter")
        doc_type = doc.get("type", "unknown")

        if strategy == "sentence":
            child_items, doc_parents = chunk_parent_child_sentences(
                doc_text=text,
                doc_id=doc_id,
                chapter=chapter,
                doc_type=doc_type,
                max_words=max_words,
                overlap_sentences=overlap_sentences,
                parent_start_index=parent_counter,
                extract_ner=extract_ner,
            )
            all_parents.update(doc_parents)
            parent_counter += len(doc_parents)

            for chunk_text, parent_id in child_items:
                chunk_data = {
                    "chunk_id": f"chunk_{chunk_counter}",
                    "parent_id": parent_id,
                    "original_doc_id": doc_id,
                    "chapter": chapter,
                    "type": doc_type,
                    "text": chunk_text,
                }
                if extract_ner:
                    parent_ents = all_parents.get(parent_id, {}).get("entities", [])
                    chunk_data["entities"] = list(parent_ents)

                all_chunks.append(chunk_data)
                chunk_counter += 1
        else:
            text_chunks = chunk_fixed(
                text,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            for chunk_text in text_chunks:
                chunk_data = {
                    "chunk_id": f"chunk_{chunk_counter}",
                    "original_doc_id": doc_id,
                    "chapter": chapter,
                    "type": doc_type,
                    "text": chunk_text,
                }
                if extract_ner:
                    chunk_data["entities"] = extract_entities(chunk_text)

                all_chunks.append(chunk_data)
                chunk_counter += 1

    if return_parents:
        return all_chunks, all_parents
    return all_chunks


if __name__ == "__main__":
    #docs = preprocess_documents()
    #print(repr(docs[2]["text"]))  #
    chunks, parents = create_chunks(
        strategy="sentence",
        chunk_size=50,
        overlap=10,
        max_words=50,
        overlap_sentences=1,
        parent_start_index=1,
        extract_ner=True,
        return_parents=True,
    )

    print(f"--- Parent-Child Chunks with Inherited Parent NER Metadata ---")
    print(f"Total Parents Created: {len(parents)}")
    print(f"Total Child Chunks Created: {len(chunks)}")
    if chunks:
        sample_index = min(30, len(chunks) - 1)
        sample = chunks[sample_index]
        parent_doc = parents.get(sample["parent_id"], {})
        print(f"Sample [{sample['chunk_id']} -> {sample['parent_id']} | {sample['chapter']} ({sample['type'].upper()})]:")
        if 'entities' in sample:
            print(f"Inherited Entities: {sample['entities']}")
        print(f"Child Text: '{sample['text']}'")
        print(f"Parent Text: '{parent_doc.get('text', '')}'")