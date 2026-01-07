import string
from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies
from .inverted_index import InvertedIndex
from .text_utils import tokenize_text

def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    movies = load_movies()
    index = InvertedIndex()
    index.load()

    seen, results = set(),[]

    query_tokens = tokenize_text(query)

    for token in query_tokens:
        doc_ids = index.get_documents(token)
        for doc_id in doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            movie = index.docmap[doc_id]
            results.append(movie)
            if len(results) >= limit:
                break
        if len(results) >= limit:
            break

    # for movie in movies:
    #     title_tokens = tokenize_text(movie['title'])
    #     if has_matching_token(query_tokens, title_tokens):
    #         results.append(movie)
    #         if len(results) >= limit:
    #             break

    return results

def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False