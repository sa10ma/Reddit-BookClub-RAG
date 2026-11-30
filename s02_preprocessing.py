# 02_preprocessing.py
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Import document loader from step 1
from s01_documents import load_documents

# Download required NLTK resources if using stopwords/stemming/lemmatization
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    print("Downloading NLTK WordNet...")
    nltk.download("wordnet", quiet=True)


# Helper functions for text preprocessing
def normalize_whitespace(text, preserve_paragraphs=True):
    """
    Normalizes whitespace while optionally preserving '\n\n' paragraph breaks
    so downstream parent-child chunkers can split on paragraphs.
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if preserve_paragraphs:
        text = re.sub(r"\n{2,}", "\n\n", text)
        paragraphs = text.split("\n\n")
        cleaned_paras = []
        for para in paragraphs:
            para_clean = re.sub(r"[ \t\n]+", " ", para).strip()
            if para_clean:
                cleaned_paras.append(para_clean)
        return "\n\n".join(cleaned_paras)

    return re.sub(r"\s+", " ", text).strip()


def whitespace_tokenize(text):
    return text.split()


def make_lowercase(text):
    return text.lower()


def remove_urls(text):
    return re.sub(r"http\S+|www\.\S+", "", text)


def remove_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_numbers(text):
    return re.sub(r"\d+", "", text)


# Main text preprocessing function
def preprocess_text(
    text,
    lowercase=False,          # Set to False by default to preserve capitalization for RAG/LLM context
    remove_url=True,
    remove_punct=False,       # Set to False by default to keep sentence structure for embeddings
    remove_num=False,
    normalize_space=True,
    preserve_paragraphs=True, # Keep True so '\n\n' parent paragraph breaks survive
    remove_stop_words=False,  # Kept False so LLM receives natural English
    preserve_negation=True,
    use_stemming=False,
    use_lemmatization=False,
):
    if lowercase:
        text = make_lowercase(text)

    if remove_url:
        text = remove_urls(text)

    if remove_punct:
        text = remove_punctuation(text)

    if remove_num:
        text = remove_numbers(text)

    if remove_stop_words:
        tokens = whitespace_tokenize(text)
        custom_stopwords = set(stopwords.words("english"))

        if preserve_negation:
            # Remove common negation words from stopwords
            negation_words = {"not", "no", "nor", "never"}
            custom_stopwords = {
                word
                for word in custom_stopwords
                if word not in negation_words and not word.endswith("n't")
            }

        tokens = [word for word in tokens if word not in custom_stopwords]
        text = " ".join(tokens)

    if use_stemming:
        stemmer = PorterStemmer()
        tokens = whitespace_tokenize(text)
        tokens = [stemmer.stem(word) for word in tokens]
        text = " ".join(tokens)

    if use_lemmatization:
        lemmatizer = WordNetLemmatizer()
        tokens = whitespace_tokenize(text)
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        text = " ".join(tokens)

    if normalize_space:
        text = normalize_whitespace(text, preserve_paragraphs=preserve_paragraphs)

    return text


def preprocess_documents(
    file_path="data/sparknotes_bluesteye.json",
    lowercase=False,
    remove_url=True,
    remove_punct=False,
    remove_num=False,
    normalize_space=True,
    preserve_paragraphs=True,
    remove_stop_words=False,
    preserve_negation=True,
    use_stemming=False,
    use_lemmatization=False,
):
    """
    Loads raw SparkNotes documents, applies text cleaning while preserving
    chapter and type metadata, and returns the preprocessed document list.
    """
    raw_docs = load_documents(file_path=file_path)
    processed_docs = []

    for doc in raw_docs:
        cleaned_text = preprocess_text(
            text=doc["text"],
            lowercase=lowercase,
            remove_url=remove_url,
            remove_punct=remove_punct,
            remove_num=remove_num,
            normalize_space=normalize_space,
            preserve_paragraphs=preserve_paragraphs,
            remove_stop_words=remove_stop_words,
            preserve_negation=preserve_negation,
            use_stemming=use_stemming,
            use_lemmatization=use_lemmatization,
        )

        # Keep documents that retain meaningful text after cleaning
        if len(cleaned_text) > 20:
            doc_copy = doc.copy()
            doc_copy["text"] = cleaned_text
            processed_docs.append(doc_copy)

    return processed_docs


if __name__ == "__main__":
    docs = preprocess_documents()
    print(f"Successfully preprocessed {len(docs)} documents.")
    if docs:
        para_count = len([p for p in docs[0]["text"].split("\n\n") if p.strip()])
        print("\nSample Preprocessed Document:")
        print(
            f"ID: {docs[0]['id']} | Chapter: {docs[0]['chapter']} | "
            f"Type: {docs[0]['type']} | Paragraphs: {para_count}"
        )
        print(f"Text: {docs[0]['text'][:120]}...")