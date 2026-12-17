"""
classify.py
-----------
Trains a classifier on the training set of a dataset and measures it on the
validation set (and, with --test, on the test set).

    training set    the classifier learns from it
    validation set  compare classifiers and choose settings (k, smoothing, ...) on it
    test set        measure the classifier you finally chose, ONCE, at the very end

    python classify.py -c knn -d scorch_map -k 5            # k-NN with k = 5
    python classify.py -c knn -d scorch_map -k 5 --map      # its decision map
    python classify.py -c knn -d flare -k 15 --scale        # scale features to [0, 1] first
    python classify.py -c knn -d flare -k 5 --scale --explain 3   # why example 3 got its label
    python classify.py -c nb -d transmissions --smoothing 1  # Naive Bayes
    python classify.py -c nb -d transmissions --top-words 10 # the most telling words
    python classify.py -c majority -d flare                  # the baseline
    python classify.py -c knn -d scorch_map --sweep 1,3,5,9,25   # compare several k on validation
    python classify.py -c knn -d scorch_map -k 9 --test      # final check on the test set
    python classify.py --list                                # the datasets

Run python classify.py -h for all options.
"""

import argparse
import math
import sys
import time

import classifiers
import data
import display
import util

CLASSIFIERS = ('majority', 'knn', 'nb')
DEFAULT_DATASET = {'majority': 'flare', 'knn': 'scorch_map', 'nb': 'transmissions'}
DISTANCES = {'euclidean': 'euclideanDistance', 'manhattan': 'manhattanDistance'}


def parseArgs(argv):
    p = argparse.ArgumentParser(description="Train a classifier and measure it on the validation set "
                                            "(and, with --test, on the test set).")
    p.add_argument('-c', '--classifier', choices=CLASSIFIERS, default='knn')
    p.add_argument('-d', '--dataset', choices=sorted(data.DATASETS), help="default: depends on -c")
    p.add_argument('-k', type=int, default=1, help="k-NN: the number of neighbours (default 1)")
    p.add_argument('--distance', choices=sorted(DISTANCES), default='euclidean', help="k-NN distance")
    p.add_argument('--scale', action='store_true',
                   help="rescale every feature to [0, 1] with a MinMaxScaler fitted on the training set")
    p.add_argument('--smoothing', type=float, default=1.0, help="Naive Bayes add-k smoothing (default 1)")
    p.add_argument('--map', action='store_true', help="scorch_map: show the decision map")
    p.add_argument('-t', '--text', action='store_true', help="--map: draw the map as text")
    p.add_argument('--explain', type=int, metavar='I', help="explain validation example I")
    p.add_argument('--top-words', type=int, metavar='N',
                   help="Naive Bayes: the N tokens that point most strongly to each label")
    p.add_argument('--errors', type=int, metavar='N', help="show N misclassified validation examples")
    p.add_argument('--sweep', metavar='V1,V2,...',
                   help="k-NN: try these values of k; Naive Bayes: these smoothing values. Prints the "
                        "training and validation accuracy of each (never the test accuracy)")
    p.add_argument('--test', action='store_true',
                   help="also measure the classifier on the test set (do this once, at the end, "
                        "after choosing every setting on the validation set)")
    p.add_argument('--list', action='store_true', help="list the datasets")
    args = p.parse_args(argv)
    if args.sweep is not None:
        if args.classifier == 'majority':
            p.error("--sweep needs -c knn or -c nb")
        if args.test:
            p.error("--sweep compares settings on the validation set; use --test only for the setting "
                    "you finally chose")
        try:
            conv = int if args.classifier == 'knn' else float
            args.sweep = [conv(v) for v in args.sweep.split(',') if v.strip()]
        except ValueError:
            p.error("--sweep expects comma-separated numbers, e.g. --sweep 1,3,5")
        if not args.sweep or (args.classifier == 'knn' and min(args.sweep) < 1):
            p.error("--sweep expects positive values")
    if args.dataset is None:
        args.dataset = DEFAULT_DATASET[args.classifier]
    kind = data.DATASETS[args.dataset][0]
    if args.classifier == 'nb' and kind != 'text':
        p.error("-c nb works on text (transmissions); for %s use -c knn" % args.dataset)
    if args.classifier == 'knn' and kind == 'text':
        p.error("-c knn needs numeric features; use -c nb for %s" % args.dataset)
    if args.map and args.dataset != 'scorch_map':
        p.error("--map only works with -d scorch_map (2 features)")
    return args


def describe(args, k):
    if args.classifier == 'majority':
        s = 'majority vote (the baseline)'
    elif args.classifier == 'knn':
        s = '%d-NN, %s distance' % (k, args.distance)
    elif args.classifier == 'nb':
        s = 'Bernoulli Naive Bayes, smoothing %g' % args.smoothing
    if args.scale:
        s += ', features scaled to [0, 1]'
    return s


def makeClassifier(args, k=None, smoothing=None):
    if args.classifier == 'majority':
        return classifiers.MajorityClassifier()
    if args.classifier == 'knn':
        return classifiers.KNNClassifier(k or args.k, getattr(classifiers, DISTANCES[args.distance]))
    return classifiers.NaiveBayesClassifier(args.smoothing if smoothing is None else smoothing)


def pct(x):
    return '%5.1f%%' % (100 * x)


def main(argv=None):
    args = parseArgs(argv if argv is not None else sys.argv[1:])
    if args.list:
        for name, (kind, desc) in data.DATASETS.items():
            print('%-14s %-8s %s' % (name, kind, desc))
        return

    names, trainX, trainY = data.load(args.dataset, 'train')
    _, valX, valY = data.load(args.dataset, 'validation')
    testX = testY = None
    if args.test:
        _, testX, testY = data.load(args.dataset, 'test')
    rawValX = valX
    transform = None
    if data.DATASETS[args.dataset][0] == 'text':
        trainX = [m.split() for m in trainX]       # the tokens: the words, as written
        valX = [m.split() for m in valX]
        if args.test:
            testX = [m.split() for m in testX]
    elif args.scale:
        scaler = classifiers.MinMaxScaler().fit(trainX)   # fitted on the training set only
        transform = scaler.transform
        trainX, valX = scaler.transform(trainX), scaler.transform(valX)
        if args.test:
            testX = scaler.transform(testX)

    print('Dataset: %s (%d training, %d validation%s examples, %s)'
          % (args.dataset, len(trainX), len(valX), ', %d test' % len(testX) if args.test else '',
             '%d features: %s' % (len(names), ', '.join(names)) if names else 'text'))

    if args.sweep is not None:
        sweep(args, trainX, trainY, valX, valY)
        return

    k = args.k
    clf = makeClassifier(args)
    print('Classifier: %s' % describe(args, k))
    t0 = time.perf_counter()
    clf.train(trainX, trainY)
    t1 = time.perf_counter()
    valPred = clf.classifyAll(valX)
    t2 = time.perf_counter()
    trainPred = clf.classifyAll(trainX)

    def line(name, pred, gold):
        right = sum(p == g for p, g in zip(pred, gold))
        print('%-21s %s  (%d/%d)' % (name, pct(data.accuracy(pred, gold)), right, len(gold)))
    line('Training accuracy:', trainPred, trainY)
    line('Validation accuracy:', valPred, valY)
    if args.test:
        line('Test accuracy:', clf.classifyAll(testX), testY)
    print('Time: train %.3f s, classify %d validation examples %.3f s (%.2f ms each)'
          % (t1 - t0, len(valX), t2 - t1, 1000 * (t2 - t1) / max(1, len(valX))))
    print('Confusion matrix (validation):')
    print(data.formatConfusion(valPred, valY))

    if args.errors:
        print('\nMisclassified validation examples:')
        shown = 0
        for i, (p, g) in enumerate(zip(valPred, valY)):
            if p != g and shown < args.errors:
                shown += 1
                print('  #%-4d actual %-9s predicted %-9s %s' % (i, g, p, short(rawValX[i])))
    if args.top_words:
        topWords(clf, args.top_words)
    if args.explain is not None:
        explain(args, clf, trainX, trainY, valX, rawValX, valY, args.explain, names)
    if args.map:
        grid = display.predictGrid(clf, transform)
        rawTrainX = data.load(args.dataset, 'train')[1]
        title = 'scorch_map: ' + describe(args, k)
        if args.text or not display.windowMap(grid, rawTrainX, trainY, title):
            print('\nDecision map (%s):' % describe(args, k))
            print(display.textMap(grid, rawTrainX, trainY))


def sweep(args, trainX, trainY, valX, valY):
    knn = args.classifier == 'knn'
    name = 'k' if knn else 'smoothing'
    desc = ('k-NN, %s distance' % args.distance) if knn else 'Bernoulli Naive Bayes'
    print('Classifier: %s%s' % (desc, ', features scaled to [0, 1]' if args.scale else ''))
    print('%10s  %9s  %11s' % (name, 'training', 'validation'))
    best = None
    for v in args.sweep:
        clf = makeClassifier(args, k=v if knn else None, smoothing=None if knn else v)
        clf.train(trainX, trainY)
        tr = data.accuracy(clf.classifyAll(trainX), trainY)
        va = data.accuracy(clf.classifyAll(valX), valY)
        print('%10s  %9s  %11s' % ('%g' % v, pct(tr), pct(va)))
        if best is None or va > best[1]:
            best = (v, va)
    print('Best on the validation set: %s = %g (%s); the first one wins a tie.'
          % (name, best[0], pct(best[1]).strip()))
    print('The test set was not used. Measure your final choice on it once, with --test.')


def short(x, n=90):
    s = x if isinstance(x, str) else '[' + ', '.join('%g' % v for v in x) + ']'
    return s if len(s) <= n else s[:n - 3] + '...'


def topWords(clf, n):
    labels = clf.labels
    vocab = sorted(clf.vocabulary)
    for c in labels:
        others = [o for o in labels if o != c]
        scored = []
        for w in vocab:
            ratio = clf.likelihood(w, c) / max(clf.likelihood(w, o) for o in others)
            scored.append((-ratio, w))
        scored.sort()
        print('\nTokens whose presence points most strongly to %s '
              '(P(token present | %s) / P(token present | other)):' % (c, c))
        print('    ' + ', '.join('%s (%.1f)' % (w, -r) for r, w in scored[:n]))


def explain(args, clf, trainX, trainY, valX, rawValX, valY, i, names):
    print('\nValidation example #%d: %s' % (i, short(rawValX[i], 200)))
    print('Actual label: %s, predicted: %s' % (valY[i], clf.classify(valX[i])))
    if args.classifier == 'knn':
        print('Its %d nearest training examples:' % clf.k)
        for rank, j in enumerate(clf.neighbours(valX[i]), 1):
            print('  %2d. #%-4d %-9s distance %.4f   %s'
                  % (rank, j, trainY[j], clf.distance(valX[i], trainX[j]), short(trainX[j], 70)))
    elif args.classifier == 'nb':
        joint = clf.logJointProbabilities(valX[i])
        total = util.logSumExp(list(joint.values()))
        for c in clf.labels:
            print('  log P(%s, x) = %10.3f   P(%s | x) = %.4f' % (c, joint[c], c, math.exp(joint[c] - total)))
        print('Tokens: %s' % ' '.join(t if t in clf.vocabulary else '(%s)' % t for t in valX[i]))
        print('(tokens in brackets are not in the vocabulary and are ignored; repeats count once; '
              'the other %d vocabulary tokens are absent, and count too)'
              % (len(clf.vocabulary) - len(set(valX[i]) & clf.vocabulary)))


if __name__ == '__main__':
    try:
        main()
    except util.NotImplementedYet as e:
        sys.exit(str(e))
