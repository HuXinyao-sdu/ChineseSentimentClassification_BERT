# -*- coding: utf-8 -*-
"""
BERT 中文情感分类 —— 本地推理后端（独立文件，对应原 Notebook 第 14 节）
- Notebook（1-13 节）负责训练、测试评估与结果可视化，权重保存到 bert_frozen / bert_full
- 本文件仅依赖 Python 标准库 + notebook 同款 torch / transformers，加载已保存权重
- 托管交互页面，提供 /api/predict 在线推理与 /api/info 实验指标
- 启动： python app.py  （默认 http://127.0.0.1:5000）
"""
import csv
import json
import os
import random
import re
import threading
import time
import torch
import torch.nn.functional as F
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, parse_qs
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_FILE = os.path.join(BASE_DIR, "中文情感分类_project.html")
MAX_LEN = 128
PORT = int(os.environ.get("PORT", "5000"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 三个独立页面：路由别名 + 原始中文文件名，均可直接访问
PAGES = {
    "/": "中文情感分类_project.html",
    "/index.html": "中文情感分类_project.html",
    "/intro": "中文情感分类_project.html",
    "/中文情感分类_project.html": "中文情感分类_project.html",
    "/predict": "中文情感分类_在线预测.html",
    "/中文情感分类_在线预测.html": "中文情感分类_在线预测.html",
    "/results": "中文情感分类_实验结果.html",
    "/中文情感分类_实验结果.html": "中文情感分类_实验结果.html",
}
ASSETS = {
    "demo.css": "text/css; charset=utf-8",
    "demo.js": "application/javascript; charset=utf-8",
}

MODEL_DIRS = {
    "frozen": os.path.join(BASE_DIR, "bert_frozen"),
    "full": os.path.join(BASE_DIR, "bert_full"),
}
ID2LABEL = {0: "负向", 1: "正向"}

# ---- 外卖样本池：waimai_10k 全量清洗后的候选，供 /api/random 抽取 ----
# 口径与页面 50 条样本一致：长度 8–42 字，去网址、重复标点、乱码与数字串
SAMPLE_CSV_CANDIDATES = (
    os.path.join(BASE_DIR, "data", "waimai_10k.csv"),
    os.path.join(BASE_DIR, "_data", "waimai_10k.csv"),
    os.path.join(BASE_DIR, os.pardir, "_data", "waimai_10k.csv"),
)
_NOISE = re.compile(r"http|www\.|【|】|\.{3,}|。{2,}|[!！]{2,}|[?？]{2,}|(\S)\1{3,}")
# 粗口与广告腔不进样本池（页面上直接展示原文，读起来不合适）
_RUDE = re.compile(r"傻逼|傻屄|妈的|他妈|操你|我操|卧槽|狗日的|婊子|代开发票|加微信")
_SAMPLES = {0: [], 1: []}
_SAMPLE_SOURCE = None


def _load_samples():
    """启动时读一次 CSV（约 0.9 MB / 20 ms），筛出候选并按标签分组。"""
    global _SAMPLE_SOURCE
    for path in SAMPLE_CSV_CANDIDATES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                text = (row.get("review") or "").strip()
                try:
                    label = int(row.get("label"))
                except (TypeError, ValueError):
                    continue
                if label not in (0, 1):
                    continue
                if not 8 <= len(text) <= 42 or "\n" in text:
                    continue
                if _NOISE.search(text) or _RUDE.search(text) or sum(c.isdigit() for c in text) > 4:
                    continue
                _SAMPLES[label].append(text)
        for key in (0, 1):
            seen, uniq = set(), []
            for text in _SAMPLES[key]:
                if text in seen:
                    continue
                seen.add(text)
                uniq.append(text)
            _SAMPLES[key] = uniq
        _SAMPLE_SOURCE = os.path.relpath(path, BASE_DIR)
        print("[启动] 样本池 %s：正向 %d 条，负向 %d 条"
              % (os.path.basename(path), len(_SAMPLES[1]), len(_SAMPLES[0])))
        return True
    print("[警告] 未找到 waimai_10k.csv，/api/random 不可用，页面会退回前端 50 条")
    return False


def _pick_sample(kind=None):
    """默认正负各半抽一条，kind 取 pos / neg 时定向抽取。"""
    label = 1 if kind == "pos" else 0 if kind == "neg" else random.getrandbits(1)
    if not _SAMPLES[label]:
        label = 1 - label
    pool = _SAMPLES[label]
    if not pool:
        return None
    return random.choice(pool), label

# ---- 与 notebook / paper_ieee/metrics.json 一致的真实实验指标（测试集 1200 条，seed 42） ----
EXP_INFO = {
    "device": DEVICE,
    "max_len": MAX_LEN,
    "models": {
        "b1": {
            "name": "词 TF-IDF + LR（jieba 分词）",
            "acc": 0.8958, "precision": 0.8962, "recall": 0.8960, "f1": 0.8958,
            "features": 20000, "fit_s": 0.12, "infer_ms": 0.681,
        },
        "b2": {
            "name": "字符 n-gram + LinearSVC",
            "acc": 0.9208, "precision": 0.9212, "recall": 0.9211, "f1": 0.9208,
            "features": 200000, "vec_s": 14.37, "fit_s": 0.18, "infer_ms": 0.955,
        },
        "frozen": {
            "name": "BERT 冻结骨干",
            "acc": 0.7658, "precision": 0.7713, "recall": 0.7648, "f1": 0.7642,
            "train_time_s": 64.1, "peak_mem_gb": 1.71, "infer_ms": 3.729,
            "trainable_params": 1538, "total_params": 102269186,
        },
        "full": {
            "name": "BERT 全参数微调",
            "acc": 0.9483, "precision": 0.9486, "recall": 0.9485, "f1": 0.9483,
            "train_time_s": 192.9, "peak_mem_gb": 3.41, "infer_ms": 3.737,
            "trainable_params": 102269186, "total_params": 102269186,
        },
    },
    "confusion": {
        # 行=真实[负向,正向]，列=预测[负向,正向]
        "b1": [[540, 52], [73, 535]],
        "b2": [[555, 37], [58, 550]],
        "frozen": [[409, 183], [98, 510]],
        "full": [[571, 21], [41, 567]],
    },
    "curves": {
        "frozen": {
            "loss": [0.7081, 0.6428, 0.6181],
            "acc": [0.6383, 0.7267, 0.7425],
            "f1": [0.6379, 0.7262, 0.7418],
        },
        "full": {
            "loss": [0.3100, 0.1387, 0.0639],
            "acc": [0.8917, 0.9400, 0.9425],
            "f1": [0.8916, 0.9400, 0.9425],
        },
    },
    # 三种子（42 / 43 / 44）测试集均值 ± 样本标准差，单位 %
    "grid": [
        {"scope": "BERT 冻结骨干", "lr": "2e-5", "acc": "78.08 ± 1.32", "f1": "77.97 ± 1.36"},
        {"scope": "BERT 冻结骨干", "lr": "1e-3", "acc": "85.78 ± 0.48", "f1": "85.76 ± 0.49"},
        {"scope": "BERT 全参数微调", "lr": "2e-5", "acc": "95.05 ± 0.21", "f1": "95.05 ± 0.21"},
        {"scope": "BERT 全参数微调", "lr": "1e-3", "acc": "49.3 / 49.3 / 50.7", "f1": "33.0 / 33.0 / 33.6"},
    ],
    # 按字符长度分桶的测试集准确率，字符口径（非 token）
    "len_bins": [
        {"bucket": "<40", "n": 189, "b1": 0.8889, "b2": 0.8889, "frozen": 0.7513, "full": 0.9365},
        {"bucket": "40-79", "n": 451, "b1": 0.8869, "b2": 0.9157, "frozen": 0.7783, "full": 0.9557},
        {"bucket": "80-119", "n": 184, "b1": 0.9348, "b2": 0.9239, "frozen": 0.7174, "full": 0.9565},
        {"bucket": "120-199", "n": 288, "b1": 0.8889, "b2": 0.9340, "frozen": 0.7847, "full": 0.9375},
        {"bucket": ">=200", "n": 88, "b1": 0.8977, "b2": 0.9659, "frozen": 0.7727, "full": 0.9545},
    ],
    "majority": {"acc": 0.4933, "f1": 0.3304},
    "flops": "10.88 GFLOPs / 样本",
}

# 模型与分词器懒加载，推理共用一把锁，避免并发下批量状态混乱
_models = {}
_tokenizers = {}
_lock = threading.Lock()
_load_error = None


def _load_all():
    global _load_error
    for tag, path in MODEL_DIRS.items():
        _tokenizers[tag] = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.to(DEVICE).eval()
        _models[tag] = model
    print(f"[启动] 两个模型已加载到 {DEVICE}")


@torch.no_grad()
def _infer(tag, text):
    tok = _tokenizers[tag]
    model = _models[tag]
    inputs = tok(
        text, truncation=True, padding="max_length",
        max_length=MAX_LEN, return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    logits = model(**inputs).logits
    probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
    pred = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "label": ID2LABEL[pred],
        "confidence": round(float(probs[pred]), 4),
        "probs": [round(float(probs[0]), 4), round(float(probs[1]), 4)],
    }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        except FileNotFoundError:
            self._send_json({"error": "文件不存在"}, 404)

    def do_OPTIONS(self):
        self._send_json({"ok": True})

    def do_GET(self):
        raw_query = self.path.split("?", 1)[1] if "?" in self.path else ""
        path = unquote(self.path.split("?")[0])
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path in PAGES:
            self._send_file(os.path.join(BASE_DIR, PAGES[path]), "text/html; charset=utf-8")
        elif path.lstrip("/") in ASSETS:
            name = path.lstrip("/")
            self._send_file(os.path.join(BASE_DIR, name), ASSETS[name])
        elif path == "/api/random":
            kind = (parse_qs(raw_query).get("label") or ["any"])[0]
            picked = _pick_sample(kind if kind in ("pos", "neg") else None)
            if picked is None:
                self._send_json({"error": "样本池为空，请确认 data/waimai_10k.csv 是否存在"}, 503)
                return
            text, label = picked
            self._send_json({
                "text": text,
                "label": label,
                "label_name": ID2LABEL[label],
                "chars": len(text),
                "source": _SAMPLE_SOURCE,
                "pool": {"pos": len(_SAMPLES[1]), "neg": len(_SAMPLES[0])},
            })
        elif path == "/api/info":
            self._send_json(EXP_INFO)
        elif path.startswith("/static/"):
            name = os.path.basename(path)
            static = os.path.join(BASE_DIR, name)
            ext = os.path.splitext(name)[1].lower()
            ctype = {".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json"}.get(ext, "application/octet-stream")
            self._send_file(static, ctype)
        else:
            self._send_json({"error": "路由不存在"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/predict":
            self._send_json({"error": "路由不存在"}, 404)
            return
        if _load_error is not None:
            self._send_json({"error": f"模型加载失败: {_load_error}"}, 503)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
        except Exception as e:
            self._send_json({"error": f"请求解析失败: {e}"}, 400)
            return

        text = (data.get("text") or "").strip()
        if not text:
            self._send_json({"error": "请输入评论文本"}, 400)
            return
        if len(text) > 2000:
            self._send_json({"error": "文本过长（上限 2000 字）"}, 400)
            return

        model_tag = data.get("model", "both")
        if model_tag not in ("frozen", "full", "both"):
            self._send_json({"error": "model 仅支持 frozen / full / both"}, 400)
            return

        started = time.time()
        result = {"text": text, "device": DEVICE}
        try:
            with _lock:
                if model_tag in ("frozen", "both"):
                    result["frozen"] = _infer("frozen", text)
                if model_tag in ("full", "both"):
                    result["full"] = _infer("full", text)
            result["elapsed_ms"] = round((time.time() - started) * 1000, 2)
            self._send_json(result)
        except Exception as e:
            self._send_json({"error": f"推理失败: {e}"}, 500)

    def log_message(self, fmt, *args):
        print("[访问]", fmt % args)


def main():
    global _load_error
    _load_samples()
    try:
        _load_all()
    except Exception as e:
        _load_error = str(e)
        print("[警告] 模型加载失败，页面仍可访问，但在线推理不可用:", e)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[启动] 交互演示地址: http://127.0.0.1:{PORT}")
    print("[启动] 按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[停止] 服务已退出")
        server.shutdown()


if __name__ == "__main__":
    main()
