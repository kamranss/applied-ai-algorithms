"""
Train a simple k-NN model to predict online shopping revenue.
"""

import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Read the CSV into feature vectors and binary labels; return (evidence, labels).
    """
    months = {
        "JAN": 0, "FEB": 1, "MAR": 2, "APR": 3, "MAY": 4, "JUNE": 5,
        "JUL": 6, "AUG": 7, "SEP": 8, "OCT": 9, "NOV": 10, "DEC": 11
    }

    evidence = []
    labels = []

    with open(filename, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:

            month = months[row["Month"].strip().upper()]
            visitor = 1 if row["VisitorType"] == "Returning_Visitor" else 0
            weekend = 1 if row["Weekend"].strip().upper() == "TRUE" else 0
            revenue = 1 if row["Revenue"].strip().upper() == "TRUE" else 0

            ev = [
                int(row["Administrative"]),
                float(row["Administrative_Duration"]),
                int(row["Informational"]),
                float(row["Informational_Duration"]),
                int(row["ProductRelated"]),
                float(row["ProductRelated_Duration"]),
                float(row["BounceRates"]),
                float(row["ExitRates"]),
                float(row["PageValues"]),
                float(row["SpecialDay"]),
                month,
                int(row["OperatingSystems"]),
                int(row["Browser"]),
                int(row["Region"]),
                int(row["TrafficType"]),
                visitor,
                weekend
            ]

            evidence.append(ev)
            labels.append(revenue)

    return (evidence, labels)


def train_model(evidence, labels):
    """
    Fit a 1-nearest neighbor classifier on the provided data.
    """
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model


def evaluate(labels, predictions):
    """
    Return sensitivity and specificity comparing predictions to labels.
    """
    positives = 0
    positives_correct = 0
    negatives = 0
    negatives_correct = 0

    for actual, predicted in zip(labels, predictions):
        if actual == 1:
            positives += 1
            if predicted == 1:
                positives_correct += 1
        else:
            negatives += 1
            if predicted == 0:
                negatives_correct += 1

    sensitivity = positives_correct / positives
    specificity = negatives_correct / negatives
    return (sensitivity, specificity)


if __name__ == "__main__":
    main()
