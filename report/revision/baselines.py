# -*- coding: utf-8 -*-
"""
Lexical baselines for the revision (reviewer PO-3).
B1: jieba word segmentation + TF-IDF word(1,2) + LogisticRegression   (baseline already in paper, now with explicit segmentation)
B2: no segmentation + TF-IDF char_wb(3,5) + LinearSVC                 (strong lexical baseline the reviewer asks for)
Both use the official train/test split; nothing is tuned on test.
Writes baseline_results.json next to this script.
"""
import os, json, time
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import numpy as np
import jieba
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

jieba.setLogLevel(20)
OUT = os.path.dirname(os.path.abspath(__file__))
ds = load_dataset('lansinuote/ChnSentiCorp')
tr_txt, te_txt = ds['train']['text'], ds['test']['text']
y_tr, y_te = np.array(ds['train']['label']), np.array(ds['test']['label'])

t0 = time.time()
tr_cut = [' '.join(jieba.lcut(t)) for t in tr_txt]
te_cut = [' '.join(jieba.lcut(t)) for t in te_txt]
cut_time = time.time() - t0
avg_len = np.mean([len(s.split()) for s in tr_cut])
print(f'jieba: {cut_time:.1f}s for 10800 docs, avg {avg_len:.1f} tokens/doc')

def evaluate(name, y, p, extra=None):
    r = dict(model=name,
             accuracy=float(accuracy_score(y, p)),
             precision=float(precision_score(y, p, average='macro')),
             recall=float(recall_score(y, p, average='macro')),
             macro_f1=float(f1_score(y, p, average='macro')),
             f1_pos=float(f1_score(y, p, pos_label=1)),
             cm=confusion_matrix(y, p).tolist())
    if extra:
        r.update(extra)
    print(f"{name}: acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
          f"F1pos={r['f1_pos']:.4f} cm={r['cm']}")
    return r

results = {}

# ---------- B1: word(1,2) TF-IDF + LR ----------
t0 = time.time()
v1 = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
Xtr = v1.fit_transform(tr_cut); Xte = v1.transform(te_cut)
clf1 = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, y_tr)
p1 = clf1.predict(Xte)
fit1 = time.time() - t0
train_acc1 = accuracy_score(y_tr, clf1.predict(Xtr))
t0 = time.time()
for t in te_cut[:200]:
    clf1.predict(v1.transform([t]))
lat1 = (time.time() - t0) / 200 * 1000
results['b1_word_lr'] = evaluate('B1 jieba word(1,2)+LR', y_te, p1,
                                 dict(fit_time_s=fit1, train_acc=train_acc1,
                                      latency_ms=lat1, dim=int(Xtr.shape[1])))

# ---------- B2: char_wb(3,5) TF-IDF + LinearSVC ----------
t0 = time.time()
v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=200000,
                     sublinear_tf=True)
Xtr2 = v2.fit_transform(tr_txt); Xte2 = v2.transform(te_txt)
clf2 = LinearSVC(C=1.0).fit(Xtr2, y_tr)
p2 = clf2.predict(Xte2)
fit2 = time.time() - t0
train_acc2 = accuracy_score(y_tr, clf2.predict(Xtr2))
t0 = time.time()
for t in te_txt[:200]:
    clf2.predict(v2.transform([t]))
lat2 = (time.time() - t0) / 200 * 1000
results['b2_char_svc'] = evaluate('B2 char_wb(3,5)+LinearSVC', y_te, p2,
                                  dict(fit_time_s=fit2, train_acc=train_acc2,
                                       latency_ms=lat2, dim=int(Xtr2.shape[1])))

with open(os.path.join(OUT, 'baseline_results.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('saved baseline_results.json')
