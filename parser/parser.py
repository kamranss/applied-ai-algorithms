"""
Parse sentences with a simple CFG and extract noun phrase chunks.
"""

import nltk
import sys

TERMINALS = """
Adj -> "country" | "dreadful" | "enigmatical" | "little" | "moist" | "red"
Adv -> "down" | "here" | "never"
Conj -> "and" | "until"
Det -> "a" | "an" | "his" | "my" | "the"
N -> "armchair" | "companion" | "day" | "door" | "hand" | "he" | "himself"
N -> "holmes" | "home" | "i" | "mess" | "paint" | "palm" | "pipe" | "she"
N -> "smile" | "thursday" | "walk" | "we" | "word"
P -> "at" | "before" | "in" | "of" | "on" | "to"
V -> "arrived" | "came" | "chuckled" | "had" | "lit" | "said" | "sat"
V -> "smiled" | "tell" | "were"
"""

NONTERMINALS = """
S -> NP VP | S Conj S
NP -> N | Det N | Det AdjP N | NP PP
AdjP -> Adj | Adj AdjP
VP -> V | V NP | V PP | V NP PP | Adv VP | VP Adv
PP -> P NP
"""

grammar = nltk.CFG.fromstring(NONTERMINALS + TERMINALS)
parser = nltk.ChartParser(grammar)


def main():

    # If filename specified, read sentence from file
    if len(sys.argv) == 2:
        with open(sys.argv[1]) as f:
            s = f.read()

    # Otherwise, get sentence as input
    else:
        s = input("Sentence: ")

    # Convert input into list of words
    s = preprocess(s)

    # Attempt to parse sentence
    try:
        trees = list(parser.parse(s))
    except ValueError as e:
        print(e)
        return
    if not trees:
        print("Could not parse sentence.")
        return

    # Print each tree with noun phrase chunks
    for tree in trees:
        tree.pretty_print()

        print("Noun Phrase Chunks")
        for np in np_chunk(tree):
            print(" ".join(np.flatten()))


def preprocess(sentence):
    """
    Tokenize sentence, lowercase words, and drop tokens without letters.
    """
    words = nltk.word_tokenize(sentence.lower())
    result = []

    for word in words:
        for char in word:
            if char.isalpha():
                result.append(word)
                break

    return result


def np_chunk(tree):
    """
    Return all noun phrase chunks that do not contain smaller NPs.
    """
    chunks = []

    for subtree in tree.subtrees():
        if subtree.label() == "NP":
            has_np_inside = False
            for child in subtree.subtrees():
                if child != subtree and child.label() == "NP":
                    has_np_inside = True
                    break
            if not has_np_inside:
                chunks.append(subtree)

    return chunks


if __name__ == "__main__":
    main()
