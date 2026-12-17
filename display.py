"""
display.py
----------
Draws the decision map of a classifier on the scorch_map dataset: the colour
of every cell is the label the classifier predicts there, and the letters are
the training examples.

You do NOT need to read this file.
"""

import os
import sys

MAP_W, MAP_H = 60, 24          # the map is 60 x 24 km; one cell per km
REGION = {'safe': '.', 'crank': ':', 'storm': '~'}
POINT = {'safe': 'S', 'crank': 'C', 'storm': 'Z'}
COLORS = {'safe': '#e9dcb8', 'crank': '#c9654f', 'storm': '#6f87b8'}
POINT_COLORS = {'safe': '#8a7440', 'crank': '#6e1f12', 'storm': '#1f2f5c'}
ANSI = {'safe': '\033[43m', 'crank': '\033[41m', 'storm': '\033[44m'}
RESET = '\033[0m'


def cellCenters():
    """(row, col, [x, y]) for every cell of the map. y grows downwards, like a row."""
    return [(r, c, [c + 0.5, r + 0.5]) for r in range(MAP_H) for c in range(MAP_W)]


def predictGrid(classifier, transform=None):
    cells = cellCenters()
    points = [p for _, _, p in cells]
    if transform:
        points = transform(points)
    predictions = classifier.classifyAll(points)
    grid = [[None] * MAP_W for _ in range(MAP_H)]
    for (r, c, _), label in zip(cells, predictions):
        grid[r][c] = label
    return grid


def pointGrid(data, labels):
    grid = {}
    for (x, y), label in zip(data, labels):
        cell = (min(MAP_H - 1, int(y)), min(MAP_W - 1, int(x)))
        grid.setdefault(cell, label)
    return grid


def textMap(grid, data, labels, color=None):
    if color is None:
        color = sys.stdout.isatty() and os.environ.get('TERM') != 'dumb'
    points = pointGrid(data, labels)
    lines = ['+' + '-' * MAP_W + '+']
    for r in range(MAP_H):
        row = []
        for c in range(MAP_W):
            label = grid[r][c]
            ch = POINT[points[(r, c)]] if (r, c) in points else REGION.get(label, '?')
            row.append(ANSI.get(label, '') + ch + RESET if color else ch)
        lines.append('|' + ''.join(row) + '|')
    lines.append('+' + '-' * MAP_W + '+')
    lines.append('regions: ' + ', '.join("%s '%s'" % (l, REGION[l]) for l in REGION)
                 + '   training examples: ' + ', '.join("%s '%s'" % (l, POINT[l]) for l in POINT))
    return '\n'.join(lines)


def windowMap(grid, data, labels, title):
    """Shows the map in a window. Returns False if there is no display."""
    try:
        import tkinter
        root = tkinter.Tk()
    except Exception:
        return False
    C = 14
    root.title(title)
    canvas = tkinter.Canvas(root, width=MAP_W * C, height=MAP_H * C + 28, bg='white',
                            highlightthickness=0)
    canvas.pack()
    for r in range(MAP_H):
        for c in range(MAP_W):
            canvas.create_rectangle(c * C, r * C, (c + 1) * C, (r + 1) * C,
                                    fill=COLORS.get(grid[r][c], '#999999'), width=0)
    for (x, y), label in zip(data, labels):
        cx, cy = x * C, y * C
        canvas.create_oval(cx - 3.5, cy - 3.5, cx + 3.5, cy + 3.5, fill=POINT_COLORS[label],
                           outline='white')
    x = 8
    for label in COLORS:
        canvas.create_rectangle(x, MAP_H * C + 8, x + 14, MAP_H * C + 22, fill=COLORS[label], width=0)
        canvas.create_text(x + 20, MAP_H * C + 15, text=label, anchor='w')
        x += 90
    canvas.create_text(MAP_W * C - 8, MAP_H * C + 15, anchor='e',
                       text='dots: training examples   (close the window to quit)')
    root.mainloop()
    return True
