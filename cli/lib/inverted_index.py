import os
import pickle
import math
from collections import defaultdict, Counter
from .text_utils import tokenize_text
from .search_utils import ( 
    DEFAULT_SEARCH_LIMIT, 
    CACHE_DIR, 
    BM25_K1, 
    BM25_B, 
    load_movies, 
    format_search_result
)

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.term_frequencies = defaultdict(Counter)
        self.doc_lengths: dict[int, int] = {}
        self.index_path = os.path.join(CACHE_DIR, 'index.pkl')
        self.docmap_path = os.path.join(CACHE_DIR, 'docmap.pkl')
        self.tf_path = os.path.join(CACHE_DIR, 'term_frequencies.pkl')
        self.doc_lengths_path = os.path.join(CACHE_DIR, 'doc_lengths.pkl')

    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            doc_id = movie['id']
            doc_description = f"{movie['title']} {movie['description']}"
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, doc_description)

    def save(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, 'wb') as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, 'wb') as f:
            pickle.dump(self.docmap, f)
        with open(self.tf_path, 'wb') as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, 'wb') as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        if not os.path.exists(self.index_path) \
        or not os.path.exists(self.docmap_path) \
        or not os.path.exists(self.tf_path) \
        or not os.path.exists(self.doc_lengths_path):
            raise FileNotFoundError("Inverted index files not found. Please build the index first.")
        with open(self.index_path, 'rb') as f:
            self.index = pickle.load(f)
        with open(self.docmap_path, 'rb') as f:
            self.docmap = pickle.load(f)
        with open(self.tf_path, 'rb') as f:
            self.term_frequencies = pickle.load(f)
        with open(self.doc_lengths_path, 'rb') as f:
            self.doc_lengths = pickle.load(f)

    def get_documents(self, term: str) -> list[int]:
        token = term.lower()
        doc_ids = self.index.get(token, set())
        return sorted(list(doc_ids))

    def get_tf(self, doc_id: int, term: str):
        tokens = tokenize_text(term)
        if len(tokens) != 1:
            raise ValueError("Term should be a single token after preprocessing.")
        token = tokens[0]
        tf_counter = self.term_frequencies.get(doc_id, Counter())
        return tf_counter.get(token, 0)

    def get_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) != 1:
            raise ValueError("Term should be a single token after preprocessing.")
        token = token[0]
        totalDocs = len(self.docmap)
        matchDocs = len(self.index[token])
        idf = math.log((totalDocs + 1) / (matchDocs + 1))
        return idf

    def get_bm25_tf(self, doc_id: int, term: str, k1=BM25_K1, b=BM25_B) -> float:
        docLength = self.doc_lengths.get(doc_id, 0)
        avgDocLength = self.__get_avg_doc_length()
        if avgDocLength > 0:
            length_norm = 1 - b + b * (docLength / avgDocLength)
        else:
            length_norm = 1

        tf = self.get_tf(doc_id, term)
        bm25_tf = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return bm25_tf

    def get_bm25_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) != 1:
            raise ValueError("Term should be a single token after preprocessing.")
        token = token[0]
        totalDocs = len(self.docmap)
        matchDocs = len(self.index[token])
        idf = math.log((totalDocs - matchDocs + 0.5) / (matchDocs + 0.5) + 1)
        return idf

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        query_tokens = tokenize_text(query)
        scores = defaultdict(float)
    
        for doc_id in self.docmap:
            score = 0.0
            for token in query_tokens:
                score += self.bm25(doc_id, token)
            scores[doc_id] = score

        ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]

        results = []
        for doc_id, score in ranked_docs:
            movie = self.docmap[doc_id]
            formatted_result = format_search_result(
                doc_id=movie['id'],
                title=movie['title'],
                document=movie['description'],
                score=score,
            )
            results.append(formatted_result)

        return results

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id] = len(tokens)
    
    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths or len(self.doc_lengths) == 0:
            return 0.0
        total_length = sum(self.doc_lengths.values())
        return total_length / len(self.doc_lengths)

def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()

def tf_command(doc_id: int, term: str) -> int:
    index = InvertedIndex()
    index.load()
    return index.get_tf(doc_id, term)

def idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_idf(term)

def tf_idf_command(doc_id: int, term: str) -> float:
    tf = tf_command(doc_id, term)
    idf = idf_command(term)
    return tf * idf

def bm25_tf_command(doc_id: int, term: str, k1=BM25_K1, b=BM25_B) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_tf(doc_id, term, k1, b)

def bm25_idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    return index.get_bm25_idf(term)

def bm25_search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    index = InvertedIndex()
    index.load()
    return index.bm25_search(query, limit)