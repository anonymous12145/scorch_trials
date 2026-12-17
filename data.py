"""
data.py
-------
Loads the datasets in data/ and measures how good a classifier is.

Every dataset has three splits:
    train       the examples a classifier learns from
    validation  unseen examples, for comparing classifiers and choosing settings (k, smoothing, ...)
    test        unseen examples, used ONCE at the end to report the final accuracy

You should read this file, but you do NOT need to edit it.

Numeric datasets (scorch_map, flare) are CSV files: one example per line,
the features first and the label last.
    load('flare', 'train')   ->  (featureNames, data, labels)
    data   = [[36.9, 71.0, ...], [38.2, 104.0, ...], ...]   one list per example
    labels = ['immune', 'crank', ...]                         one label per example

The text dataset (transmissions) has one message per line, 'label<TAB>text'.
    load('transmissions', 'train')   ->  (None, messages, labels)
    messages = ['Come to the safe haven ...', ...]
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')

DATASETS = {
    # name: (kind, description)
    'scorch_map': ('numeric', "2 features (x, y): where in the Scorch an encounter happened"),
    'flare': ('numeric', "8 medical measurements of a survivor"),
    'transmissions': ('text', "radio messages from the Right Arm or from WCKD"),
}
SPLITS = ('train', 'validation', 'test')


def path(name, split, folder=None):
    ext = '.txt' if DATASETS[name][0] == 'text' else '.csv'
    return os.path.join(folder or DATA_DIR, '%s_%s%s' % (name, split, ext))


def load(name, split, folder=None):
    """Returns (featureNames, data, labels). featureNames is None for text."""
    if name not in DATASETS:
        raise ValueError("unknown dataset %r (choose from %s)" % (name, ', '.join(DATASETS)))
    if DATASETS[name][0] == 'text':
        messages, labels = [], []
        with open(path(name, split, folder), encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if line:
                    label, text = line.split('\t', 1)
                    labels.append(label)
                    messages.append(text)
        return None, messages, labels
    with open(path(name, split, folder), newline='') as f:
        rows = list(csv.reader(f))
    featureNames = rows[0][:-1]
    data = [[float(v) for v in row[:-1]] for row in rows[1:]]
    labels = [row[-1] for row in rows[1:]]
    return featureNames, data, labels


# ----------------------------------------------------------------------
# Measuring a classifier
# ----------------------------------------------------------------------
def accuracy(predicted, actual):
    """The fraction of predictions that are correct."""
    if len(predicted) != len(actual):
        raise ValueError("%d predictions for %d examples" % (len(predicted), len(actual)))
    return sum(p == a for p, a in zip(predicted, actual)) / float(len(actual))


def confusionMatrix(predicted, actual, labels=None):
    """counts[actualLabel][predictedLabel] = how many examples."""
    labels = labels or sorted(set(actual) | set(predicted))
    counts = {a: {p: 0 for p in labels} for a in labels}
    for p, a in zip(predicted, actual):
        counts[a][p] += 1
    return counts


def formatConfusion(predicted, actual):
    labels = sorted(set(actual) | set(predicted))
    counts = confusionMatrix(predicted, actual, labels)
    w = max(10, max(len(l) for l in labels) + 2)
    lines = ['%-*s%s' % (w + 10, 'actual \\ predicted', ''.join('%*s' % (w, l) for l in labels))]
    for a in labels:
        lines.append('%-*s%s' % (w + 10, a, ''.join('%*d' % (w, counts[a][p]) for p in labels)))
    return '\n'.join(lines)
