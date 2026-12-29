"""Functions for Part 2 (Modelling): music genre classification."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

SEED = 42  # fixed so that every run gives the same results


def load_data(path, target="music_genre"):
    """Load the cleaned CSV and split it into features (X) and label (y)."""
    df = pd.read_csv(path).drop_duplicates()
    return df.drop(columns=target), df[target]


def split_data(X, y):
    """70% train, 15% validation, 15% test, keeping class proportions equal."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
    print(f"Train: {len(X_train)}  Validation: {len(X_val)}  Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def _tune(candidates, X_train, y_train, X_val, y_val):
    """Train each candidate and keep the one with the best validation accuracy."""
    rows, models = [], []
    for setting, model in candidates:
        model.fit(X_train, y_train)
        models.append(model)
        rows.append({"setting": setting,
                     "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
                     "val_accuracy": accuracy_score(y_val, model.predict(X_val))})
    results = pd.DataFrame(rows)
    best = results["val_accuracy"].idxmax()
    print(results.round(4).to_string(index=False))
    print("\nBest setting:", results.loc[best, "setting"])
    return models[best]


def train_decision_tree(X_train, y_train, X_val, y_val):
    """Tune max_depth, which limits overfitting."""
    candidates = [(f"max_depth={d}", DecisionTreeClassifier(max_depth=d, random_state=SEED))
                  for d in [5, 8, 10, 12, 15, 20, None]]
    return _tune(candidates, X_train, y_train, X_val, y_val)


def train_knn(X_train, y_train, X_val, y_val):
    """Tune k, the number of neighbours that vote."""
    candidates = [(f"k={k}", KNeighborsClassifier(n_neighbors=k))
                  for k in [5, 11, 21, 31, 51, 75]]
    return _tune(candidates, X_train, y_train, X_val, y_val)


def train_perceptron(X_train, y_train, X_val, y_val):
    """Single layer perceptron (no hidden layer). Tune L2 regularisation strength."""
    candidates = [("no penalty", Perceptron(random_state=SEED))]
    candidates += [(f"l2 alpha={a}", Perceptron(penalty="l2", alpha=a, random_state=SEED))
                   for a in [0.00001, 0.0001, 0.001]]
    return _tune(candidates, X_train, y_train, X_val, y_val)


def evaluate(model, X_test, y_test, name):
    """Accuracy, precision and confusion matrix on the unseen test set."""
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    # macro = average precision over the 10 genres, each weighted equally
    precision = precision_score(y_test, pred, average="macro", zero_division=0)
    print(f"{name}\nAccuracy : {accuracy:.4f}\nPrecision: {precision:.4f} (macro)\n")
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {name}")
    plt.show()
    return {"model": name, "accuracy": accuracy, "precision": precision}


def compare(results):
    """Table and bar chart comparing the three models."""
    table = pd.DataFrame(results).set_index("model")
    ax = table.plot.bar(rot=0, figsize=(8, 4), ylim=(0, 1), title="Test set comparison")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f")
    plt.show()
    return table.round(4)
