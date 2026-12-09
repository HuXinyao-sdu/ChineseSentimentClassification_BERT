# ===================== 可直接粘进 notebook 的单元（基线修正版）=====================
# 说明：替换原来第 4 节的 TF-IDF 基线单元。原来的写法用 sklearn 默认分词，
# 中文会按标点切成"块"而不是词，严重低估词法基线。这里给两个正确基线。
# 依赖：pip install jieba（其余同 notebook）

import jieba, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

jieba.setLogLevel(20)

tr_cut = [' '.join(jieba.lcut(t)) for t in ds['train']['text']]
te_cut = [' '.join(jieba.lcut(t)) for t in ds['test']['text']]
print(f'jieba 平均词数/条：{sum(len(s.split()) for s in tr_cut)/len(tr_cut):.1f}')


def report(name, y_true, y_pred, extra=''):
    print(f'{name}: Acc={accuracy_score(y_true,y_pred):.4f} '
          f'Macro-F1={f1_score(y_true,y_pred,average="macro"):.4f} '
          f'P={precision_score(y_true,y_pred,average="macro"):.4f} '
          f'R={recall_score(y_true,y_pred,average="macro"):.4f} {extra}')
    print('  混淆矩阵(行=真实[负,正])：', confusion_matrix(y_true, y_pred).tolist())


# ---- 基线 1：jieba 分词 + TF-IDF word(1,2) + 逻辑回归 ----
v1 = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
Xtr1, Xte1 = v1.fit_transform(tr_cut), v1.transform(te_cut)
lr = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr1, y_train)
p1 = lr.predict(Xte1)
t0 = time.time()
for t in te_cut[:200]:
    lr.predict(v1.transform([t]))
report('基线1  jieba+word(1,2)+LR', y_test, p1, f'| 推理 {(time.time()-t0)/200*1000:.3f} ms/条')

# ---- 基线 2：不分词 char_wb(3,5) + LinearSVC（更强的词法基线）----
v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=200000, sublinear_tf=True)
Xtr2, Xte2 = v2.fit_transform(ds['train']['text']), v2.transform(ds['test']['text'])
svc = LinearSVC(C=1.0).fit(Xtr2, y_train)
p2 = svc.predict(Xte2)
t0 = time.time()
for t in ds['test']['text'][:200]:
    svc.predict(v2.transform([t]))
report('基线2  char_wb(3,5)+LinearSVC', y_test, p2, f'| 推理 {(time.time()-t0)/200*1000:.3f} ms/条')

# ---- 参考：多数类下限 ----
from collections import Counter
major = Counter(y_train).most_common(1)[0][0]
report(f'多数类基线(全预测{major})', y_test, [major] * len(y_test))
