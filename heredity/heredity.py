"""
Estimate gene and trait probabilities for a family using Bayesian inference.
"""

import csv
import itertools
import sys

PROBS = {

    # Unconditional probabilities for having gene
    "gene": {
        2: 0.01,
        1: 0.03,
        0: 0.96
    },

    "trait": {

        # Probability of trait given two copies of gene
        2: {
            True: 0.65,
            False: 0.35
        },

        # Probability of trait given one copy of gene
        1: {
            True: 0.56,
            False: 0.44
        },

        # Probability of trait given no gene
        0: {
            True: 0.01,
            False: 0.99
        }
    },

    # Mutation probability
    "mutation": 0.01
}


def main():

    # Check for proper usage
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")
    people = load_data(sys.argv[1])

    # Keep track of gene and trait probabilities for each person
    probabilities = {
        person: {
            "gene": {
                2: 0,
                1: 0,
                0: 0
            },
            "trait": {
                True: 0,
                False: 0
            }
        }
        for person in people
    }

    # Loop over all sets of people who might have the trait
    names = set(people)
    for have_trait in powerset(names):

        # Check if current set of people violates known information
        fails_evidence = any(
            (people[person]["trait"] is not None and
             people[person]["trait"] != (person in have_trait))
            for person in names
        )
        if fails_evidence:
            continue

        # Loop over all sets of people who might have the gene
        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                # Update probabilities with new joint probability
                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    # Ensure probabilities sum to 1
    normalize(probabilities)

    # Print results
    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")


def load_data(filename):
    """
    Load CSV rows into a dict keyed by person with parents and trait info.
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (True if row["trait"] == "1" else
                          False if row["trait"] == "0" else None)
            }
    return data


def powerset(s):
    """
    Return a list of all subsets of set s.
    """
    s = list(s)
    return [
        set(s) for s in itertools.chain.from_iterable(
            itertools.combinations(s, r) for r in range(len(s) + 1)
        )
    ]


def joint_probability(people, one_gene, two_genes, have_trait):
    """
    Compute joint probability for gene counts and traits across all people.
    """
    prob = 1

    for person in people:
        info = people[person]
        mother = info["mother"]
        father = info["father"]

        if person in two_genes:
            genes = 2
        elif person in one_gene:
            genes = 1
        else:
            genes = 0

        trait = person in have_trait

        if mother is None and father is None:
            
            gene_prob = PROBS["gene"][genes]
        else:
          
            mutation = PROBS["mutation"]

            def pass_prob(parent_name):
                if parent_name in two_genes:
                    return 1 - mutation
                elif parent_name in one_gene:
                    return 0.5
                else:
                    return mutation

            mom_pass = pass_prob(mother)
            dad_pass = pass_prob(father)

            if genes == 2:
                gene_prob = mom_pass * dad_pass
            elif genes == 1:
                gene_prob = mom_pass * (1 - dad_pass) + (1 - mom_pass) * dad_pass
            else: 
                gene_prob = (1 - mom_pass) * (1 - dad_pass)

        trait_prob = PROBS["trait"][genes][trait]

        prob *= gene_prob * trait_prob

    return prob


def update(probabilities, one_gene, two_genes, have_trait, p):
    """
    Add joint probability p into each person's gene and trait totals.
    """
    for person in probabilities:
        if person in two_genes:
            genes = 2
        elif person in one_gene:
            genes = 1
        else:
            genes = 0

        trait = person in have_trait

        probabilities[person]["gene"][genes] += p
        probabilities[person]["trait"][trait] += p


def normalize(probabilities):
    """
    Normalize each gene and trait distribution to sum to 1.
    """
    for person in probabilities:
        # Normalize gene distribution
        gene_total = sum(probabilities[person]["gene"].values())
        if gene_total != 0:
            for g in probabilities[person]["gene"]:
                probabilities[person]["gene"][g] /= gene_total

        # Normalize trait distribution
        trait_total = sum(probabilities[person]["trait"].values())
        if trait_total != 0:
            for t in probabilities[person]["trait"]:
                probabilities[person]["trait"][t] /= trait_total


if __name__ == "__main__":
    main()
