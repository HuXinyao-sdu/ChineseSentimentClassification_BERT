import os, re, time
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import numpy as np, jieba
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

jieba.setLogLevel(20)
PUNCT = re.compile(r'^[\s\W_]+$', re.UNICODE)

def cut_one(t):
    return ' '.join(w for w in (x.strip() for x in jieba.lcut(t, HMM=True))
                    if w and not PUNCT.match(w))

ds = load_dataset('lansinuote/ChnSentiCorp')
tr = [cut_one(t) for t in ds['train']['text']]
te = [cut_one(t) for t in ds['test']['text']]
ytr = np.array(ds['train']['label']); yte = np.array(ds['test']['label'])

for ng in [(1, 1), (1, 2)]:
    t0 = time.time()
    v = TfidfVectorizer(max_features=20000, ngram_range=ng)
    Xtr = v.fit_transform(tr); Xte = v.transform(te)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, ytr)
    p = clf.predict(Xte)
    name = f'ngram={ng}'
    uni = sum(1 for f in v.get_feature_names_out() if ' ' not in f)
    bi = len(v.vocabulary_) - uni
    print(f'{name:12s} dim={len(v.vocabulary_):6d} 一元={uni:6d} 二元={bi:6d} '
          f'acc={accuracy_score(yte,p):.4f} f1={f1_score(yte,p,average="macro"):.4f} '
          f'nnz/row={Xtr.nnz/Xtr.shape[0]:.1f} {time.time()-t0:.1f}s')

# 看二元组里权重最高的那些，判断它们是不是真的在表达情感
v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
Xtr = v.fit_transform(tr)
names = v.get_feature_names_out()
cls = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, ytr)
w = cls.coef_[0]
bi_idx = [i for i, f in enumerate(names) if ' ' in f]
pos = sorted(bi_idx, key=lambda i: -w[i])[:12]
neg = sorted(bi_idx, key=lambda i: w[i])[:12]
print('\n最正向的二元组:', [names[i].replace(' ', '|') for i in pos])
print('最负向的二元组:', [names[i].replace(' ', '|') for i in neg])
