#!/usr/bin/env python3

import os
import argparse
from lib.keyword_search import search_command
from lib.inverted_index import (
    build_command,
    tf_command,
    idf_command, 
    tf_idf_command, 
    bm25_tf_command,
    bm25_idf_command, 
    bm25_search_command
)
from lib.search_utils import BM25_K1, BM25_B, DEFAULT_SEARCH_LIMIT

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build the inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency for a term in a document")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="Term to get IDF")

    tf_idf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF for a term in a document")
    tf_idf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_idf_parser.add_argument("term", type=str, help="Term to get TF-IDF for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF for a term in a document")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="BM25 k1 parameter (default: 1.5)")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="BM25 b parameter (default: 0.75)")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF for a term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF")

    bm25_search_parser = subparsers.add_parser("bm25search", help="Search movies using BM25")
    bm25_search_parser.add_argument("query", type=str, help="Search query")
    bm25_search_parser.add_argument("limit", type=int, nargs='?', default=DEFAULT_SEARCH_LIMIT, help="Number of results to return (default: 5)")

    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = search_command(args.query)
            for i, result in enumerate(results, start=1):
                print(f"{i}. {result['title']}")
        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully.")
        case "tf":
            frequency = tf_command(args.doc_id, args.term)
            print(f"Term Frequency of '{args.term}' in document '{args.doc_id}': {frequency}")
        case "idf":
            idf_value = idf_command(args.term)
            print(f"Inverse Document Frequency of '{args.term}': {idf_value:.2f}")
        case "tfidf":
            tf_idf_value = tf_idf_command(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf_value:.2f}")
        case "bm25tf":
            bm25_tf_value = bm25_tf_command(args.doc_id, args.term, args.k1)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf_value:.2f}")
        case "bm25idf":
            bm25_idf_value = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf_value:.2f}")
        case "bm25search":
            bm25_results = bm25_search_command(args.query, args.limit)
            for i, result in enumerate(bm25_results, start=1):
                print(f"{i}. ({bm25_results[i-1]['id']}) {result['title']} - Score: {result['score']:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()