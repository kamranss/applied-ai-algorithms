"""
Compute PageRank scores by sampling and iterative updating.
"""

import os
import random
import re
import sys

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse HTML files and return a mapping from page to its outgoing links.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution for the next page from `page`.
    """
    pages = list(corpus.keys())
    n = len(pages)

    # If no outgoing links, treat it as linking to all pages
    links = corpus[page]
    if len(links) == 0:
        return {p: 1 / n for p in pages}

    # Start with random jump part
    probs = {p: (1 - damping_factor) / n for p in pages}

    # Add damping part for linked pages
    share = damping_factor / len(links)
    for linked_page in links:
        probs[linked_page] += share

    return probs


def sample_pagerank(corpus, damping_factor, n):
    """
    Estimate PageRank by random walks of length n using the transition model.
    """
    pages = list(corpus.keys())
    counts = {p: 0 for p in pages}

    current = random.choice(pages)

    for _ in range(n):
        counts[current] += 1
        model = transition_model(corpus, current, damping_factor)
        next_pages = list(model.keys())
        weights = [model[p] for p in next_pages]
        current = random.choices(next_pages, weights=weights, k=1)[0]

    ranks = {p: counts[p] / n for p in pages}
    return ranks


def iterate_pagerank(corpus, damping_factor):
    """
    Compute PageRank iteratively until values stabilize.
    """
    pages = list(corpus.keys())
    n = len(pages)

    # Treat pages with no links as linking to all pages
    for p in pages:
        if len(corpus[p]) == 0:
            corpus[p] = set(pages)

    ranks = {p: 1 / n for p in pages}

    while True:
        new_ranks = {}
        for p in pages:
            rank = (1 - damping_factor) / n

            total = 0
            for q in pages:
                if p in corpus[q]:
                    total += ranks[q] / len(corpus[q])

            rank += damping_factor * total
            new_ranks[p] = rank

        diffs = [abs(new_ranks[p] - ranks[p]) for p in pages]
        ranks = new_ranks

        if max(diffs) < 0.001:
            break

    # Normalize just in case
    total_rank = sum(ranks.values())
    ranks = {p: ranks[p] / total_rank for p in pages}

    return ranks


if __name__ == "__main__":
    main()
