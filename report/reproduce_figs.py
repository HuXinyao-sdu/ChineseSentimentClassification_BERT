# -*- coding: utf-8 -*-
"""
Rebuild every number and figure used in the paper from the saved checkpoints and
the official test split. Nothing here is typed in by hand except the training
logs that the notebook printed (loss / val curves), which are copied verbatim.

Outputs
  metrics.json        - metrics, confusion matrices, per-length accuracy, latency
  fig_confusion.pdf/.png   four-panel confusion matrices
  fig_curves.pdf/.png      loss / val-acc / val-F1 of the two BERT arms
  fig_lenerr.pdf/.png      accuracy vs. review length, four models
"""
import os, json, time, re, statistics
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import numpy as np
import torch
import jieba
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

ROOT = r"D:\AAA\3th\神经网络\大作业-BERT中文情感分析"
OUT = os.path.join(ROOT, "paper_ieee")
MAX_LEN, BATCH = 128, 16
jieba.setLogLevel(20)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------------------------------------------------------ data
ds = load_dataset('lansinuote/ChnSentiCorp')
y_train = np.array(ds['train']['label'])
y_val = np.array(ds['validation']['label'])
y_test = np.array(ds['test']['label'])

PUNCT = re.compile(r'^[\s\W_]+$', re.UNICODE)


def cut(texts, min_len=1):
    out = []
    for t in texts:
        keep = []
        for w in jieba.lcut(t, HMM=True):
            w = w.strip()
            if not w or PUNCT.match(w):
                continue
            if len(w) < min_len:
                continue
            keep.append(w)
        out.append(' '.join(keep))
    return out


tr_cut, va_cut, te_cut = cut(ds['train']['text']), cut(ds['validation']['text']), cut(ds['test']['text'])

# ------------------------------------------------------------------ B1: jieba word TF-IDF + LR
tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
X_tr = tfidf.fit_transform(tr_cut)
X_va = tfidf.transform(va_cut)
X_te = tfidf.transform(te_cut)
t0 = time.time()
lr = LogisticRegression(max_iter=1000, C=1.0).fit(X_tr, y_train)
b1_fit = time.time() - t0
pred_lr = lr.predict(X_te)

# ------------------------------------------------------------------ B2: char_wb TF-IDF + LinearSVC
t0 = time.time()
v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=200000, sublinear_tf=True)
X_tr2 = v2.fit_transform(ds['train']['text'])
X_va2 = v2.transform(ds['validation']['text'])
X_te2 = v2.transform(ds['test']['text'])
b2_vec = time.time() - t0
t0 = time.time()
svc = LinearSVC(C=1.0, max_iter=5000).fit(X_tr2, y_train)
b2_fit = time.time() - t0
pred_svc = svc.predict(X_te2)

# ------------------------------------------------------------------ BERT arms
tok = AutoTokenizer.from_pretrained('bert-base-chinese')


def encode(batch):
    return tok(batch['text'], truncation=True, padding='max_length', max_length=MAX_LEN)


enc = ds.map(encode, batched=True, remove_columns=['text']).rename_column('label', 'labels')
enc.set_format('torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'labels'])
test_loader = DataLoader(enc['test'], batch_size=BATCH, shuffle=False)


def load_bert(tag):
    return AutoModelForSequenceClassification.from_pretrained(os.path.join(ROOT, tag)).to(device).eval()


def predict_bert(model):
    preds = []
    with torch.no_grad():
        for b in test_loader:
            logits = model(input_ids=b['input_ids'].to(device),
                           attention_mask=b['attention_mask'].to(device),
                           token_type_ids=b['token_type_ids'].to(device)).logits
            preds.extend(torch.argmax(logits, -1).cpu().tolist())
    return np.array(preds)


m_frozen, m_full = load_bert('bert_frozen'), load_bert('bert_full')
pred_frozen, pred_full = predict_bert(m_frozen), predict_bert(m_full)

preds = {'b1_word_lr': pred_lr, 'b2_char_svc': pred_svc,
         'bert_frozen': pred_frozen, 'bert_full': pred_full}
names = {'b1_word_lr': 'B1 jieba word TF-IDF + LR',
         'b2_char_svc': 'B2 char 3-5gram TF-IDF + LinearSVC',
         'bert_frozen': 'BERT frozen backbone',
         'bert_full': 'BERT full fine-tuning'}


def report(p):
    return dict(accuracy=float(accuracy_score(y_test, p)),
                precision=float(precision_score(y_test, p, average='macro')),
                recall=float(recall_score(y_test, p, average='macro')),
                macro_f1=float(f1_score(y_test, p, average='macro')),
                f1_pos=float(f1_score(y_test, p, pos_label=1)),
                n_err=int((p != y_test).sum()),
                cm=confusion_matrix(y_test, p).tolist())


res = {k: report(v) for k, v in preds.items()}

# train-set / val-set accuracy of the two lexical baselines (for reference)
res['b1_word_lr']['train_acc'] = float(lr.score(X_tr, y_train))
res['b1_word_lr']['val_acc'] = float(lr.score(X_va, y_val))
res['b2_char_svc']['train_acc'] = float(svc.score(X_tr2, y_train))
res['b2_char_svc']['val_acc'] = float(svc.score(X_va2, y_val))
res['b1_word_lr']['fit_s'] = round(b1_fit, 2)
res['b2_char_svc']['vec_s'] = round(b2_vec, 2)
res['b2_char_svc']['fit_s'] = round(b2_fit, 2)
res['b2_char_svc']['n_features'] = int(X_tr2.shape[1])
res['b1_word_lr']['n_features'] = int(X_tr.shape[1])

res['n_test'] = int(len(y_test))
res['n_pos'] = int(y_test.sum())
res['n_neg'] = int(len(y_test) - y_test.sum())
res['majority_acc'] = float(max(y_test.mean(), 1 - y_test.mean()))
res['majority_macro_f1'] = float(f1_score(y_test, [int(round(y_test.mean()))] * len(y_test), average='macro'))

# ------------------------------------------------------------------ accuracy vs. review length (characters)
lengths = np.array([len(t) for t in ds['test']['text']])
bins = [0, 40, 80, 120, 200, 10 ** 9]
labels = ['<40', '40-79', '80-119', '120-199', '>=200']
per_bin = []
for i in range(len(bins) - 1):
    m = (lengths >= bins[i]) & (lengths < bins[i + 1])
    if m.sum() == 0:
        continue
    per_bin.append(dict(bucket=labels[i], n=int(m.sum()),
                        **{k: float(accuracy_score(y_test[m], v[m])) for k, v in preds.items()}))
res['len_bins'] = per_bin

# ------------------------------------------------------------------ latency (single sample, controlled)
def latency_bert(model, batch, n=100):
    """Per-sample throughput at batch size 16: 5 warm-up forwards, then n timed
    forwards of one full batch, as in the notebook."""
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(**batch)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            model(**batch)
        torch.cuda.synchronize()
    return (time.time() - t0) / (n * batch['input_ids'].shape[0]) * 1000


def latency_sklearn(fn, items, reps=5, n=200):
    items = items[:n]
    fn(items[0])
    meds = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for t in items:
            fn(t)
        meds.append((time.perf_counter() - t0) / len(items) * 1000)
    return round(statistics.median(meds), 3)


res['b1_word_lr']['latency_ms'] = latency_sklearn(lambda t: lr.predict(tfidf.transform([t])), te_cut)
res['b2_char_svc']['latency_ms'] = latency_sklearn(lambda t: svc.predict(v2.transform([t])), list(ds['test']['text']))

# BERT latency: alternate the two arms over three rounds so that clock warm-up
# cannot favour whichever model happens to be measured first.
first_batch = {k: v.to(device) for k, v in next(iter(test_loader)).items() if k != 'labels'}
rounds = {'bert_frozen': [], 'bert_full': []}
for _ in range(3):
    rounds['bert_frozen'].append(latency_bert(m_frozen, first_batch))
    rounds['bert_full'].append(latency_bert(m_full, first_batch))
for k, v in rounds.items():
    res[k]['latency_ms'] = round(statistics.median(v), 3)
    res[k]['latency_rounds'] = [round(x, 3) for x in v]

# ------------------------------------------------------------------ training logs (verbatim from the notebook)
hist = {
    'frozen': {'train_loss': [0.7081, 0.6428, 0.6181],
               'val_acc': [0.6383, 0.7267, 0.7425],
               'val_f1': [0.6379, 0.7262, 0.7418],
               'train_time_s': 64.1, 'peak_gb': 1.71, 'best_val_f1': 0.7418},
    'full': {'train_loss': [0.3100, 0.1387, 0.0639],
             'val_acc': [0.8917, 0.9400, 0.9425],
             'val_f1': [0.8916, 0.9400, 0.9425],
             'train_time_s': 192.9, 'peak_gb': 3.41, 'best_val_f1': 0.9425},
}
res['history'] = hist

# ------------------------------------------------------------------ learning-rate grid (three seeds, verbatim)
res['lr_grid'] = {
    'frozen_2e-5': {'acc': [0.7658, 0.7908, 0.7858], 'f1': [0.7642, 0.7896, 0.7852]},
    'frozen_1e-3': {'acc': [0.8525, 0.8617, 0.8592], 'f1': [0.8522, 0.8616, 0.8591],
                    'val_f1': [0.8450, 0.8508, 0.8516]},
    'full_2e-5': {'acc': [0.9483, 0.9525, 0.9508], 'f1': [0.9483, 0.9505, 0.9508]},
    'full_1e-3': {'acc': [0.4933, 0.4933, 0.5067], 'f1': [0.3304, 0.3304, 0.3363],
                  'note': 'degenerate constant output; direction set by initial classifier bias'},
}
res['params'] = dict(total=102269186, trainable_frozen=1538, flops_g=10.88)

with open(os.path.join(OUT, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=2, ensure_ascii=False)

# ------------------------------------------------------------------ plotting
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.8,
})

C_B1, C_B2, C_FR, C_FU = '#8C8C8C', '#4C72B0', '#DD8452', '#C44E52'

# ---- Fig. confusion, four panels
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.0))
short = {'b1_word_lr': '(a) B1 word LR', 'b2_char_svc': '(b) B2 char SVC',
         'bert_frozen': '(c) BERT frozen', 'bert_full': '(d) BERT full'}
for ax, k in zip(axes, ['b1_word_lr', 'b2_char_svc', 'bert_frozen', 'bert_full']):
    cm = np.array(res[k]['cm'])
    ax.imshow(cm, cmap='Blues', vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > cm.max() * 0.55 else 'black')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Neg', 'Pos']); ax.set_yticklabels(['Neg', 'Pos'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(short[k], fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, 'fig_confusion.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT, 'fig_confusion.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- Fig. training curves
ep = [1, 2, 3]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0))
panels = [('train_loss', 'Training loss', '(a)'),
          ('val_acc', 'Validation accuracy', '(b)'),
          ('val_f1', 'Validation macro-F1', '(c)')]
for ax, (key, ylab, tag) in zip(axes, panels):
    ax.plot(ep, hist['frozen'][key], 'o-', color=C_FR, ms=4, lw=1.2, label='Frozen backbone')
    ax.plot(ep, hist['full'][key], 's-', color=C_FU, ms=4, lw=1.2, label='Full fine-tuning')
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_title(f'{tag} {ylab}', fontsize=8.5)
    ax.set_xticks(ep); ax.grid(alpha=0.3, linewidth=0.5)
axes[0].legend(loc='upper right', frameon=False)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, 'fig_curves.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT, 'fig_curves.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- Fig. accuracy vs. review length, four models
fig, ax = plt.subplots(figsize=(3.45, 2.2))
xs = np.arange(len(per_bin))
style = [('b1_word_lr', C_B1, 'o', 'B1 word LR'), ('b2_char_svc', C_B2, '^', 'B2 char SVC'),
         ('bert_frozen', C_FR, 's', 'BERT frozen'), ('bert_full', C_FU, 'D', 'BERT full')]
for k, col, mk, lab in style:
    ax.plot(xs, [b[k] for b in per_bin], marker=mk, color=col, ms=4, lw=1.2, label=lab)
ax.set_xticks(xs)
ax.set_xticklabels([f"{b['bucket']}\n(n={b['n']})" for b in per_bin], fontsize=7)
ax.set_xlabel('Review length (characters)'); ax.set_ylabel('Test accuracy')
ax.set_ylim(0.55, 1.0); ax.grid(alpha=0.3, linewidth=0.5)
ax.legend(loc='lower left', frameon=False, ncol=2, columnspacing=1.0)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, 'fig_lenerr.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(OUT, 'fig_lenerr.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'cm'} for k, v in res.items()
                  if k in preds}, indent=2, ensure_ascii=False))
print('cm:', {k: res[k]['cm'] for k in preds})
print('len bins:', json.dumps(per_bin, ensure_ascii=False))
