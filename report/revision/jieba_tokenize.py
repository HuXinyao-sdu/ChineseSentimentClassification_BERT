# -*- coding: utf-8 -*-
"""
中文分词单元（jieba）——可直接粘进 notebook，或作为函数 import。

要点：
1) sklearn 的 TfidfVectorizer 默认按正则 \b\w\w+\b 切词，中文没有空格，
   会把"到标点为止的一整段"当成一个 token（"房间太小"、"手不能摸"），
   等于没有分词，词法基线会被严重低估。所以必须先分词，再用空格连接成
   "jieba 切好的句子" 交给 TfidfVectorizer。
2) jieba.lcut(s) 精确模式；HMM=True 时能识别未登录词（人名/新品型号）。
3) 去停用词对情感分类通常 -0.3~+0.3 个点，影响很小，但写进论文更好交代；
   这里做成可选参数，默认只去纯标点与空白。
4) 分词一次约 3 秒（10800 条），结果缓存到磁盘，避免每次重跑 notebook 都切一遍。
"""

import os
import re
import pickle
import jieba

jieba.setLogLevel(20)          # 关掉 "Building prefix dict..." 之类日志

PUNCT = re.compile(r'^[\s\W_]+$', re.UNICODE)   # 纯标点/空白


def load_stopwords(path=None):
    """返回停用词集合。path 为空时返回一个最小中文停用词表。"""
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return {w.strip() for w in f if w.strip()}
    base = """的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们
    自己 这 那 这个 那个 这些 那些 之 也 还 又 很 更 最 太 非常 特别
    在 有 我 你 他 她 它 们 上 下 里 中 个 把 被 让 给 对 从 到 会 能
    可以 但是 但 不过 然而 因为 所以 如果 虽然 而且 并且 已经 一直 还是
    什么 怎么 这样 那样 一些 一样 时候 现在 觉得 感觉 真的 其实 就是""".split()
    return set(base)


def cut_corpus(texts, stopwords=None, use_hmm=True, min_len=2,
               drop_punct=True, cache_path=None):
    """
    texts: list[str] 原始中文文本
    stopwords: set 或 None；None 表示不去停用词
    min_len: 保留的最短词长（1=全保留；2=去掉单字，通常略好）
    cache_path: 给了就把结果 pickle 下来，下次直接读
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    out = []
    for t in texts:
        ws = jieba.lcut(t, HMM=use_hmm)
        keep = []
        for w in ws:
            w = w.strip()
            if not w:
                continue
            if drop_punct and PUNCT.match(w):
                continue
            if stopwords and w in stopwords:
                continue
            if len(w) < min_len:
                continue
            keep.append(w)
        out.append(' '.join(keep))

    if cache_path:
        with open(cache_path, 'wb') as f:
            pickle.dump(out, f)
    return out


if __name__ == '__main__':
    # 自测：看分词效果与平均词数
    demo = ['这个宾馆比较陈旧了，特价的房间也很一般。总体来说一般',
            '物流太慢了，等了半个月才到，而且包装都破了，差评。']
    for s in cut_corpus(demo, stopwords=None, min_len=1):
        print(s)
    print('带停用词过滤：')
    sw = load_stopwords()
    for s in cut_corpus(demo, stopwords=sw, min_len=2):
        print(s)
