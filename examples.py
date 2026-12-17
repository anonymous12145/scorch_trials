"""
examples.py
-----------
Runs your classifiers on the small worked examples of the handout and
compares the results with the answers worked out by hand.

    python examples.py            # all examples
    python examples.py knn        # only one part: distances, scaler, knn, nb

These are only a first check: passing them does not mean that you will get
full marks, but failing them means that something is wrong. Build more
examples of your own.
"""

import math
import sys

import classifiers as C
import util

# ----------------------------------------------------------------------
# The worked k-NN example (handout, Q2): six encounters near the camp.
# ----------------------------------------------------------------------
CAMP = [[1, 1], [2, 1], [1, 3], [4, 2], [3, 4], [5, 5]]
CAMP_LABELS = ['safe', 'safe', 'crank', 'crank', 'storm', 'storm']
QUERY = [2, 3]

# ----------------------------------------------------------------------
# The worked Naive Bayes example (handout, Q3-Q4): four transmissions.
# ----------------------------------------------------------------------
RADIO = [['safe', 'haven', 'come'], ['come', 'alone'], ['not', 'safe'],
         ['haven', 'not', 'safe', 'run']]
RADIO_LABELS = ['wckd', 'wckd', 'rightarm', 'rightarm']

failures = 0
missing = 0


def check(what, got, expected, tol=1e-6):
    global failures
    ok = close(got, expected, tol)
    if not ok:
        failures += 1
    print('  %-4s %-52s %s' % ('ok' if ok else 'XX', what,
                               fmt(got) if ok else 'got %s, expected %s' % (fmt(got), fmt(expected))))


def close(a, b, tol):
    if isinstance(b, float):
        return isinstance(a, (int, float)) and abs(a - b) <= tol
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(close(a[k], b[k], tol) for k in b)
    return a == b


def fmt(x):
    if isinstance(x, float):
        return '%.6g' % x
    if isinstance(x, (list, tuple)):
        return '[' + ', '.join(fmt(v) for v in x) + ']'
    if isinstance(x, dict):
        return '{' + ', '.join('%s: %s' % (k, fmt(v)) for k, v in sorted(x.items())) + '}'
    return repr(x)


def distances():
    check('euclideanDistance([2, 3], [4, 2])', C.euclideanDistance(QUERY, [4, 2]), math.sqrt(5))
    check('manhattanDistance([2, 3], [4, 2])', C.manhattanDistance(QUERY, [4, 2]), 3.0)
    check('euclideanDistance([0, 0, 0], [1, 2, 2])', C.euclideanDistance([0, 0, 0], [1, 2, 2]), 3.0)


def scaler():
    train = [[36.5, 60.0, 4.0], [38.5, 100.0, 4.0], [37.0, 80.0, 4.0]]
    s = C.MinMaxScaler().fit(train)
    check('mins', s.mins, [36.5, 60.0, 4.0])
    check('maxs', s.maxs, [38.5, 100.0, 4.0])
    check('transform(train)', s.transform(train),
          [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.25, 0.5, 0.0]])
    check('transform([[39.5, 50.0, 9.0]]) (not clipped)', s.transform([[39.5, 50.0, 9.0]]),
          [[1.5, -0.25, 0.0]])
    check('the training data has not changed', train,
          [[36.5, 60.0, 4.0], [38.5, 100.0, 4.0], [37.0, 80.0, 4.0]])


def knn():
    for k, nbrs, label in ((1, [2], 'crank'), (3, [2, 4, 1], 'crank'), (4, [2, 4, 1, 0], 'safe'),
                           (5, [2, 4, 1, 0, 3], 'crank')):
        c = C.KNNClassifier(k)
        c.train(CAMP, CAMP_LABELS)
        check('k = %d, euclidean: neighbours of [2, 3]' % k, c.neighbours(QUERY), nbrs)
        check('k = %d, euclidean: label' % k, c.classify(QUERY), label)
    c = C.KNNClassifier(3, C.manhattanDistance)
    c.train(CAMP, CAMP_LABELS)
    check('k = 3, manhattan: neighbours of [2, 3]', c.neighbours(QUERY), [2, 1, 4])
    check('k = 3, manhattan: label', c.classify(QUERY), 'crank')


def nb():
    c = C.NaiveBayesClassifier(1.0)
    c.train(RADIO, RADIO_LABELS)
    check('labels', c.labels, ['rightarm', 'wckd'])
    check('vocabulary size', len(c.vocabulary), 6)
    check('prior(wckd)', c.prior('wckd'), 0.5)
    check('likelihood(safe, wckd) = (1+1)/(2+2)', c.likelihood('safe', 'wckd'), 2 / 4.0)
    check('likelihood(safe, rightarm) = (2+1)/(2+2)', c.likelihood('safe', 'rightarm'), 3 / 4.0)
    check('likelihood(come, rightarm) = (0+1)/(2+2)', c.likelihood('come', 'rightarm'), 1 / 4.0)
    doc = ['come', 'to', 'safe', 'haven']
    check('logJoint(come to safe haven)', c.logJointProbabilities(doc),
          {'wckd': math.log(108 / 4096.0), 'rightarm': math.log(18 / 4096.0)})
    check('classify(come to safe haven)', c.classify(doc), 'wckd')
    check('posteriors(come to safe haven)', c.posteriors(doc),
          {'wckd': 108 / 126.0, 'rightarm': 18 / 126.0})
    doc = ['not', 'safe', 'come']
    check('classify(not safe come)', c.classify(doc), 'rightarm')
    check('posteriors(not safe come)', c.posteriors(doc), {'wckd': 0.4, 'rightarm': 0.6})
    check('safe safe safe is the same as safe', c.posteriors(['safe', 'safe', 'safe']),
          c.posteriors(['safe']))
    check('the empty message: absent words are evidence too', c.posteriors([]),
          {'wckd': 72 / 108.0, 'rightarm': 36 / 108.0})
    c2 = C.NaiveBayesClassifier(0.5)
    c2.train(RADIO, RADIO_LABELS)
    check('smoothing 0.5: likelihood(safe, wckd) = 1.5/3', c2.likelihood('safe', 'wckd'), 0.5)
    big = C.NaiveBayesClassifier(1.0)
    big.train([['w%d' % i for i in range(2000)], ['w%d' % i for i in range(1000, 3000)]],
              ['wckd', 'rightarm'])
    doc = ['w%d' % i for i in range(1500)]
    post = big.posteriors(doc)
    check('3000-word vocabulary: classify (needs logs)', big.classify(doc), 'wckd')
    check('3000-word vocabulary: posteriors add up to 1', sum(post.values()), 1.0)


PARTS = [('distances', 'Q1 distances', distances), ('scaler', 'Q1 MinMaxScaler', scaler),
         ('knn', 'Q2 k-nearest neighbours', knn), ('nb', 'Q3-Q4 Naive Bayes', nb)]


def main():
    wanted = sys.argv[1:]
    for key, title, fn in PARTS:
        if wanted and key not in wanted:
            continue
        print(title)
        try:
            fn()
        except util.NotImplementedYet as e:
            global missing
            missing += 1
            print('  --   not implemented yet (%s)' % str(e).split(' (')[0])
        except Exception as e:
            global failures
            failures += 1
            print('  XX   your code raised %s: %s' % (type(e).__name__, e))
    if failures:
        print('\n%d example(s) do not match.' % failures)
    elif missing:
        print('\nEverything you have implemented so far matches (%d part(s) not implemented yet).' % missing)
    else:
        print('\nAll examples match.')


if __name__ == '__main__':
    main()
