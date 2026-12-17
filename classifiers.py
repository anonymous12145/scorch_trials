"""
classifiers.py
--------------
THE MAZE RUNNER - Mini Project 3: Classification

This is where you write your classifiers (Questions 1-4).

Every classifier has the same two methods:
    train(data, labels)    learns from the training examples
    classify(datum)        returns the predicted label of ONE example
and classifyAll(data), which is written for you.

  * A numeric example (scorch_map, flare) is a list of numbers, one per
    feature, e.g. [36.9, 71.0, 0.25, ...]. All examples have the same length.
  * A text example (transmissions) is a list of tokens (strings), e.g.
    ['come', 'to', 'the', 'safe', 'haven']. A token may appear several times.
  * Labels are strings, e.g. 'immune' or 'wckd'.
  * Do not change the training data you are given (copy it if you need to).
  * Do not import anything outside the Python standard library (no numpy,
    no scikit-learn). The math module is all you need.
"""

import math

import util


# ----------------------------------------------------------------------
# Q0 (worked example, not graded): the majority vote
# ----------------------------------------------------------------------
class MajorityClassifier:
    """
    Not a real learner: it always predicts the label that was most common in
    the training data. Every classifier you write must beat it. Try it:
        python classify.py -c majority -d flare
    """

    def train(self, data, labels):
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        # The most common label (ties: the first in alphabetical order).
        self.guess = max(sorted(counts), key=lambda label: counts[label])

    def classify(self, datum):
        return self.guess

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q1: Distances and feature scaling
# ----------------------------------------------------------------------
def euclideanDistance(a, b):
    """
    Q1: the straight-line distance between two examples (lists of numbers
    of the same length): sqrt((a1 - b1)^2 + (a2 - b2)^2 + ...).
    """
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()


def manhattanDistance(a, b):
    """
    Q1: the sum of the absolute differences: |a1 - b1| + |a2 - b2| + ...
    """
    "*** YOUR CODE HERE ***"
    util.raiseNotDefined()


class MinMaxScaler:
    """
    Q1: rescales every feature to the range [0, 1] of the data it was fitted on.

        scaler = MinMaxScaler().fit(trainData)
        scaledTrain = scaler.transform(trainData)
        scaledValidation = scaler.transform(validationData)   # SAME scaler

    For feature j, transform maps x to (x - min_j) / (max_j - min_j), where
    min_j and max_j are the smallest and largest value of feature j in the
    data passed to fit. Values outside that range are NOT clipped (a value
    above max_j becomes more than 1). If max_j == min_j, the feature becomes
    0.0 for every example.
    """

    def fit(self, data):
        """
        Remembers the minimum and maximum of every feature in data, in
        self.mins and self.maxs (two lists, one number per feature).
        Returns self, so that you can write MinMaxScaler().fit(data).
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def transform(self, data):
        """
        Returns a NEW list of scaled examples (lists of floats). The data
        passed in must not change.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()


# ----------------------------------------------------------------------
# Q2: k-nearest neighbours
# ----------------------------------------------------------------------
class KNNClassifier:
    """
    Q2: classifies an example by a majority vote of its k nearest training
    examples.
    """

    def __init__(self, k=1, distance=euclideanDistance):
        self.k = k                      # how many neighbours vote
        self.distance = distance        # a function distance(a, b)

    def train(self, data, labels):
        """
        k-NN is a lazy learner: training only stores the examples. Keep them
        in their original order: training example i is data[i], labels[i].
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def neighbours(self, datum):
        """
        Returns the INDICES of the k training examples closest to datum,
        according to self.distance, nearest first. When two training examples
        are at the same distance, the one with the smaller index comes first.
        You may assume that 1 <= k <= the number of training examples.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def classify(self, datum):
        """
        Returns the label that appears most often among the k neighbours.
        If several labels tie for the most votes, return the one whose
        nearest neighbour is closest, i.e. the tied label that appears FIRST
        in the list returned by neighbours.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q3 and Q4: Naive Bayes for text
# ----------------------------------------------------------------------
class NaiveBayesClassifier:
    """
    Bernoulli Naive Bayes over tokens, with Laplace (add-k) smoothing
    (Lecture 12, the spam filter).

    A document is a list of tokens, but the classifier only looks at WHICH
    vocabulary tokens are present and which are absent. How often a token
    occurs does not matter: ['safe', 'safe', 'haven'] is the same as
    ['haven', 'safe']. Every token of the vocabulary is a feature with two
    values, present or absent.
    """

    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing      # the k of add-k smoothing (k > 0)

    # Q3 ---------------------------------------------------------------
    def train(self, documents, labels):
        """
        Q3: counts everything the classifier needs. Afterwards:
          self.labels      the sorted list of distinct labels
          self.vocabulary  the set of all tokens in the training documents
        and prior and likelihood below can answer from your counts.
        Count DOCUMENTS, not occurrences: a token that occurs three times in
        one document counts once for that document.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def prior(self, label):
        """
        Q3: P(label) = (number of training documents with this label)
                       / (number of training documents)
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def likelihood(self, token, label):
        """
        Q3: P(token is present | label), the probability that a document
        with this label contains the token, with add-k smoothing,
        k = self.smoothing:

            docsWith(token, label) + k
            --------------------------
               docs(label) + 2 * k

        docsWith(token, label): how many training documents with this label
        contain the token (at least once); docs(label): how many training
        documents have this label. The 2 is there because a token has two
        possible values, present and absent (with k = 1 this is the
        (count + 1) / (emails in class + 2) of the lecture).
        You only need to handle tokens that are in the vocabulary.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    # Q4 ---------------------------------------------------------------
    def logJointProbabilities(self, document):
        """
        Q4: returns a dictionary {label: log P(label, document)} with one
        entry per label, where

            log P(label, document) = log P(label)
                + sum over EVERY token w of the vocabulary of
                      log P(w | label)        if w is in the document
                      log (1 - P(w | label))  if w is not in the document

        Absent tokens count too: they are evidence. A token that occurs
        twice in the document counts once. Tokens of the document that are
        not in the vocabulary are ignored. Use math.log: the product of
        |vocabulary| probabilities is 0.0 in floating point for a large
        vocabulary (underflow).
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def classify(self, document):
        """
        Q4: the label with the highest log joint probability (ties: the first
        of them in self.labels).
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def posteriors(self, document):
        """
        Q4: returns {label: P(label | document)}. The values must add up to 1.
        Compute them from the log joint probabilities without underflow:
        util.logSumExp will help.
        """
        "*** YOUR CODE HERE ***"
        util.raiseNotDefined()

    def classifyAll(self, documents):
        return [self.classify(d) for d in documents]
