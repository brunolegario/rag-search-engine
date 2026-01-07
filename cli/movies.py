import json
from typing import Dict, Any

def load_movies_data(file_path: str) -> Dict[str, Any]:
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data

def search_movies(query: str, movies_data: Dict[str, Any]) -> None:
    results = []
    for movie in movies_data['movies']:
        if query.lower() in movie['title'].lower():
            results.append(movie)

    print(f"Searching for: {query}")
    for i in range(0, min(len(results), 5)):
        print(f"{i + 1}. {results[i]['title']}")


