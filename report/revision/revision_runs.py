# -*- coding: utf-8 -*-
"""
==========================================================
 论文修改用：BERT 实验矩阵（一次跑完，结果自动存盘）
==========================================================
用法：
  1) 直接运行：  python revision_runs.py
  2) 想少跑几个：编辑下面 RUNS 列表，注释掉不需要的行
  3) 跑完会在同目录生成 revision_results.json，
     把这个文件（或窗口里 RESULT 开头的行）发给我即可。

每个 run 都会输出：
  测试集 acc / precision / recall / macro-F1 / F1(pos) / 混淆矩阵
  校准指标 ECE(15 bins) 与 Brier score
  按 sub-word token 长度分桶的准确率（<40, 40-79, 80-119, 120-199, >=200）
  训练耗时、峰值显存、单样本推理耗时

注意：
  * 不覆盖原有的 bert_frozen / bert_full 目录（默认不存权重）
  * 断点续跑：已完成的配置会自动跳过（想重跑删掉 json 或设 FORCE=True）
  * 全程约 12-18 分钟（RTX 5070 Laptop）
"""
import os, json, time, random, warnings
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers.optimization import get_linear_schedule_with_warmup
from datasets import load_dataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# ============================ 实验矩阵 ============================
# arm: 'frozen' = 只训分类头;  'full' = 全参数微调
RUNS = [
    dict(arm='frozen', lr=2e-5, seed=42),   # 与初版一致（应重现 76.58 / 76.42）
    dict(arm='frozen', lr=2e-5, seed=43),
    dict(arm='frozen', lr=2e-5, seed=44),
    dict(arm='full',   lr=2e-5, seed=42),   # 与初版一致（应重现 94.83 / 94.83）
    dict(arm='full',   lr=2e-5, seed=43),
    dict(arm='full',   lr=2e-5, seed=44),
    dict(arm='frozen', lr=1e-3, seed=42),   # 补充：head-only 常用学习率
    dict(arm='frozen', lr=1e-3, seed=43),
    dict(arm='frozen', lr=1e-3, seed=44),
]
# =================================================================

MODEL_NAME = 'bert-base-chinese'
MAX_LEN, BATCH, EPOCHS = 128, 16, 3
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, 'revision_results.json')
FORCE = False          # True = 忽略已有结果，全部重跑
SAVE_CKPT = False      # True = 把每个 run 的权重存到 runs/ 下（占空间）

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')

ds = load_dataset('lansinuote/ChnSentiCorp')
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
raw_test = ds['test']['text']
y_test = np.array(ds['test']['label'])

# 未截断的 token 长度，用于长度分层（与论文截断口径一致）
len_test = np.array([len(x) for x in tok(list(raw_test), truncation=False)['input_ids']])


def build(split, shuffle):
    def fn(b):
        return tok(b['text'], truncation=True, padding='max_length', max_length=MAX_LEN)
    e = ds[split].map(fn, batched=True, remove_columns=['text'])
    e = e.rename_column('label', 'labels')
    e.set_format('torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'labels'])
    return DataLoader(e, batch_size=BATCH, shuffle=shuffle)

train_loader = build('train', True)
val_loader = build('validation', False)
test_loader = build('test', False)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def get_model(arm):
    m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    if arm == 'frozen':
        for n, p in m.named_parameters():
            if 'classifier' not in n:
                p.requires_grad = False
    return m.to(device)


@torch.no_grad()
def infer(model, loader):
    model.eval()
    probs, labels = [], []
    for b in loader:
        logits = model(input_ids=b['input_ids'].to(device),
                       attention_mask=b['attention_mask'].to(device),
                       token_type_ids=b['token_type_ids'].to(device)).logits
        probs.append(F.softmax(logits.float(), dim=-1).cpu())
        labels.append(b['labels'])
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def ece_brier(probs, y, bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= 1.0)
        if m.sum() == 0:
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc_b - conf_b)
        rows.append(dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=int(m.sum()),
                         acc=float(acc_b), conf=float(conf_b)))
    brier = float(np.mean((probs[:, 1] - y) ** 2))
    return float(ece), brier, rows


def len_bins(pred, y, lens):
    edges = [(0, 40), (40, 80), (80, 120), (120, 200), (200, 10 ** 9)]
    names = ['<40', '40-79', '80-119', '120-199', '>=200']
    out = []
    for (a, b), nm in zip(edges, names):
        m = (lens >= a) & (lens < b)
        if m.sum():
            out.append(dict(bucket=nm, n=int(m.sum()),
                            acc=float(accuracy_score(y[m], pred[m]))))
    return out


def train_one(cfg):
    set_seed(cfg['seed'])
    model = get_model(cfg['arm'])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'])
    total = len(train_loader) * EPOCHS
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    from torch.amp import autocast, GradScaler
    amp, scaler = (autocast('cuda'), GradScaler('cuda')) if torch.cuda.is_available() else (None, None)

    best_f1, best_state, hist = 0.0, None, []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for b in train_loader:
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            if scaler is not None:
                with amp:
                    loss = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                                 token_type_ids=b['token_type_ids'], labels=b['labels']).loss
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss = model(input_ids=b['input_ids'], attention_mask=b['attention_mask'],
                             token_type_ids=b['token_type_ids'], labels=b['labels']).loss
                loss.backward(); opt.step()
            sch.step(); tot += loss.item()
        vp, vy = infer(model, val_loader)
        va = accuracy_score(vy, vp.argmax(1)); vf = f1_score(vy, vp.argmax(1), average='macro')
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(train_loader),
                         val_acc=float(va), val_f1=float(vf)))
        print(f"  ep{ep+1}: loss={tot/len(train_loader):.4f} val_acc={va:.4f} val_f1={vf:.4f}")
        if vf > best_f1:
            best_f1 = vf
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
    model.load_state_dict(best_state)

    if SAVE_CKPT:
        d = os.path.join(HERE, 'runs', f"{cfg['arm']}_lr{cfg['lr']:g}_s{cfg['seed']}")
        model.save_pretrained(d); tok.save_pretrained(d)

    probs, y = infer(model, test_loader)
    pred = probs.argmax(1)
    ece, brier, rel = ece_brier(probs, y)

    # 单样本推理耗时（batch=16，热身5次，计时100次）
    model.eval()
    bb = next(iter(test_loader))
    bb = {k: v.to(device) for k, v in bb.items() if k != 'labels'}
    with torch.no_grad():
        for _ in range(5):
            model(**bb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(100):
            model(**bb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat = (time.time() - t1) / (100 * bb['input_ids'].shape[0]) * 1000

    return dict(
        arm=cfg['arm'], lr=cfg['lr'], seed=cfg['seed'], epochs=EPOCHS, max_len=MAX_LEN,
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, average='macro')),
        recall=float(recall_score(y, pred, average='macro')),
        macro_f1=float(f1_score(y, pred, average='macro')),
        f1_pos=float(f1_score(y, pred, pos_label=1)),
        cm=confusion_matrix(y, pred).tolist(),
        ece15=ece, brier=brier, reliability=rel,
        len_bins=len_bins(pred, y), hist=hist,
        train_time_s=round(train_time, 1), peak_mem_gb=round(peak, 2),
        infer_ms=round(lat, 3),
        n_trainable=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        n_total=int(sum(p.numel() for p in model.parameters())),
    )


if __name__ == '__main__':
    done = []
    if os.path.exists(OUT_JSON) and not FORCE:
        done = json.load(open(OUT_JSON, encoding='utf-8'))
    keys = {(d['arm'], d['lr'], d['seed']) for d in done}

    for i, cfg in enumerate(RUNS, 1):
        if (cfg['arm'], cfg['lr'], cfg['seed']) in keys:
            print(f"[{i}/{len(RUNS)}] skip (already done): {cfg}")
            continue
        print(f"\n[{i}/{len(RUNS)}] arm={cfg['arm']} lr={cfg['lr']:g} seed={cfg['seed']}")
        r = train_one(cfg)
        done.append(r)
        with open(OUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(done, f, indent=2, ensure_ascii=False)
        print("RESULT " + json.dumps({k: r[k] for k in
              ('arm', 'lr', 'seed', 'accuracy', 'macro_f1', 'f1_pos', 'ece15', 'brier',
               'train_time_s', 'peak_mem_gb', 'infer_ms')}, ensure_ascii=False))

    print('\n===== summary (test set) =====')
    print(f"{'arm':7s} {'lr':>7s} {'seed':>4s} {'acc':>7s} {'macroF1':>8s} {'ECE':>7s} {'Brier':>7s}")
    for d in done:
        print(f"{d['arm']:7s} {d['lr']:7g} {d['seed']:4d} {d['accuracy']:.4f} "
              f"{d['macro_f1']:.4f} {d['ece15']:.4f} {d['brier']:.4f}")
    print('\nsaved ->', OUT_JSON)
