from datetime import datetime
import math
import os
import sys
import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import NearestNeighbors

import getLimeExplainer
from data.getdata import loaddata
from vars import color_dict, make_meshgrid, make_meshgridLinspace, plot_contours

import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = 'docout/sections/localtoglobal/resultsSingleCustomTree/'
os.makedirs(RESULTS_DIR, exist_ok=True)
performancefile = RESULTS_DIR + 'SingleCustomTreeScores.txt'
TIMESTAMP = datetime.now().strftime("%Y-%m-%d %H%M%S")

data = 'running1'
train, cols = loaddata(data)
test, _ = loaddata(data + 'test')
modelA = pickle.load(open('blackboxes/' + data + 'A.sav', 'rb'))
modelB = pickle.load(open('blackboxes/' + data + 'B.sav', 'rb'))

def true_difference(X):
    return modelA.predict(X) * 2 + modelB.predict(X)

gdTrain = getLimeExplainer.expandDataset(train[['x1', 'x2']].values, 5, 0.5, 34)
gdTest = getLimeExplainer.expandDataset(test[['x1', 'x2']].values, 5, 0.5, 34)
predA = modelA.predict(gdTrain)
predB = modelB.predict(gdTrain)
y_meta = predA * 2 + predB

explainer = DecisionTreeClassifier(random_state=0)
explainer.fit(gdTrain, y_meta)

depth = explainer.get_depth()
n_leaves = explainer.get_n_leaves()
n_splits = explainer.tree_.node_count - n_leaves      # internal nodes
TREE_PARAMS_PER_SPLIT = 2                             # feature + threshold
n_params = n_splits * TREE_PARAMS_PER_SPLIT

X_train_eval = train[['x1', 'x2']].values
X_test_eval = test[['x1', 'x2']].values
y_train_eval = true_difference(X_train_eval)
y_test_eval = true_difference(X_test_eval)

def global_metrics(X, y):
    pred = explainer.predict(X)
    correct = int(np.sum(pred == y))
    wrong = len(y) - correct
    return {
        'n': len(y), 'correct': correct, 'wrong': wrong,
        'accuracy': metrics.accuracy_score(y, pred),
        'correct_to_wrong': correct / wrong if wrong else float('inf'),
        'precision_macro': metrics.precision_score(y, pred, average='macro', zero_division=0),
        'recall_macro': metrics.recall_score(y, pred, average='macro', zero_division=0),
    }

global_train = global_metrics(X_train_eval, y_train_eval)
global_test = global_metrics(X_test_eval, y_test_eval)

X_aug = gdTrain
global_sigma = 0.5
temp_sigma = global_sigma
neighborsDict = {}
while temp_sigma <= global_sigma * 20:
    temp_ngbrs = NearestNeighbors(radius=temp_sigma)
    temp_ngbrs.fit(X_aug)
    neighborsDict[temp_sigma] = temp_ngbrs
    temp_sigma = math.ceil((temp_sigma + 0.1) * 10) / 10

xx, yy = make_meshgridLinspace(gdTest[:, 0], gdTest[:, 1], h=0.5)
grid = np.c_[xx.ravel(), yy.ravel()]

LINES_TO_DRAW = [619, 625, 759, 755, 845, 982, 
    523, 658, 747, 792,
    608, 698, 743,
    511, 556, 600, 645, 690, 734, 779, 824,
    822, 777, 731, 686, 641, 596, 550, 505,
    812, 767, 722,  633, 588, 543, 498]

neighborhoods = {}
getLimeExplainer.local_predict_improved(grid, 0.5, 100, neighborsDict, 1.8, predA, predB,
                                        X_aug, False, xx, yy, lambda p: 4,
                                        LINES_TO_DRAW, [1, 3],
                                        explanation_out=neighborhoods)
plt.close('all')

tree_in_neighborhoods = {cnt: {'xq': e['xq'], 'sigma': e['sigma'], 'model': explainer,
                               'const_class': None, 'lines': []}
                         for cnt, e in neighborhoods.items()}
local_train = getLimeExplainer.evaluate_local_explanation(tree_in_neighborhoods, X_train_eval, y_train_eval)
local_test = getLimeExplainer.evaluate_local_explanation(tree_in_neighborhoods, X_test_eval, y_test_eval)

def splits_crossing_circle(tree, center, radius):
    t = tree.tree_
    center = np.asarray(center, dtype=float)
    used = set()
    stack = [(0, np.full(2, -np.inf), np.full(2, np.inf))]
    while stack:
        node, lo, hi = stack.pop()
        left, right = t.children_left[node], t.children_right[node]
        if left == right:                       
            continue
        f, thr = t.feature[node], t.threshold[node]
        o = 1 - f                               
        closest_o = np.clip(center[o], lo[o], hi[o])
        if (thr - center[f]) ** 2 + (closest_o - center[o]) ** 2 <= radius ** 2:
            used.add(node)
        hi_left = hi.copy() 
        hi_left[f] = thr
        lo_right = lo.copy() 
        lo_right[f] = thr
        if np.all(lo < hi_left):
            stack.append((left, lo, hi_left))
        if np.all(lo_right < hi):
            stack.append((right, lo_right, hi))
    return used

local_split_nodes = set()
for e in neighborhoods.values():
    local_split_nodes |= splits_crossing_circle(explainer, e['xq'], e['sigma'])
n_splits_local = len(local_split_nodes)
n_params_local = n_splits_local * TREE_PARAMS_PER_SPLIT

def score_row(name, m, splits, params):
    total = m.get('n_points_total', m.get('n'))
    covered = m.get('n_points_covered', total)
    evaluations = m.get('n_evaluations', total)
    return ' '.join([name, str(splits), str(params),
                     str(m['accuracy']), str(m['precision_macro']), str(m['recall_macro']),
                     str(depth), str(n_leaves),
                     str(total), str(covered), str(evaluations),
                     str(m['correct']), str(m['wrong'])])

with open(performancefile, 'a') as performanceFile:
    performanceFile.write(' '.join(['dataset', 'n_splits', 'n_params', 'accuracy', 'precision_macro', 'recall_macro',
                                    'depth', 'n_leaves', 'n_points_total', 'n_points_covered', 'n_evaluations',
                                    'correct', 'wrong']) + '\n')
    performanceFile.write(score_row('TRAIN', local_train, n_splits_local, n_params_local) + '\n')
    performanceFile.write(score_row('TEST', local_test, n_splits_local, n_params_local) + '\n')
    performanceFile.write(score_row('GLOBAL_TRAIN', global_train, n_splits, n_params) + '\n')
    performanceFile.write(score_row('GLOBAL_TEST', global_test, n_splits, n_params) + '\n')

fig, ax = plt.subplots(figsize=(10, 8))
X0, X1 = train.x1, train.x2
pxx, pyy = make_meshgrid(X0, X1, h=0.02)
z = explainer.predict(np.c_[pxx.ravel(), pyy.ravel()]).reshape(pxx.shape)
region_colors = [color_dict[data][str(c)][0] for c in range(4)]
ax.contourf(pxx, pyy, z, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
            colors=region_colors, alpha=0.7)
plot_contours(ax, modelA, pxx, pyy, levels=1, colors='black', linewidths=2, linestyles='dotted')
plot_contours(ax, modelB, pxx, pyy, levels=1, colors='black', linewidths=1)

for e in neighborhoods.values():
    ax.add_patch(plt.Circle((e['xq'][0], e['xq'][1]), e['sigma'], fill=False,
                            color='black', lw=0.5, alpha=0.5))

h = [plt.plot([], [], color=region_colors[i], linewidth=10, label=lab)[0]
     for i, lab in enumerate(["0|0", "0|1", "1|0", "1|1"])]
h += [plt.plot([], [], color='black', ls=ls, label=lab)[0]
      for ls, lab in (('dotted', 'Decision Boundary $M_A$'), ('solid', 'Decision Boundary $M_B$'))]
ax.legend(handles=h, loc='lower left', frameon=False, bbox_to_anchor=(0, -0.15), ncol=6)
ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_xlim(X0.min(), X0.max())
ax.set_ylim(X1.min(), X1.max())
ax.set_title(f"Decision tree explainer (depth {depth}, {n_leaves} leaves)")
plt.tight_layout()
plt.savefig(RESULTS_DIR + 'Tree_decisionsurface_' + data + '.jpg', dpi=150, bbox_inches='tight', pad_inches=0)
plt.close(fig)
