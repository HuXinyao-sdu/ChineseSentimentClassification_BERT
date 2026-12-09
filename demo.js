/* ============================================================
   BERT 中文情感分类 · 交互演示 · 公共脚本
   三个页面共用：侧栏状态、在线预测、实验结果绘图
   每段逻辑都先检查页面里是否存在对应节点，因此可在任意页加载
   ============================================================ */
var API_BASE = location.protocol === 'file:' ? 'http://127.0.0.1:5000' : '';
var INFO = null;
var curModel = 'both';
var curCM = 'full';

var MODEL_TITLE = {
  frozen: '冻结骨干 · 测试 Macro-F1 0.7642',
  full: '全参数微调 · 测试 Macro-F1 0.9483'
};

/* ==================== 侧栏服务状态 ==================== */
function setSvcStatus(state) {
  var dot = document.getElementById('svcDot');
  var txt = document.getElementById('svcText');
  if (!dot || !txt) return;
  dot.className = 'dot ' + (state === 'ok' ? 'ok' : 'bad');
  txt.textContent = state === 'ok' ? '推理服务已连接' : '推理服务未连接';
}

/* ==================== 在线预测 ==================== */
function predict() {
  var ta = document.getElementById('review');
  var text = ta.value.trim();
  var result = document.getElementById('result');
  if (!text) { ta.focus(); return; }

  var btn = document.getElementById('predictBtn');
  btn.disabled = true;
  btn.classList.add('loading');
  btn.querySelector('.txt').textContent = '推理中…';

  fetch(API_BASE + '/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: text, model: curModel })
  })
    .then(function (res) { return res.json().then(function (j) { return { ok: res.ok, body: j }; }); })
    .then(function (r) {
      if (!r.ok) throw new Error(r.body.error || '推理失败');
      renderResult(r.body);
      setSvcStatus('ok');
    })
    .catch(function (err) {
      result.className = 'result';
      result.innerHTML = '<div class="empty">无法连接本地推理服务<br>请先在项目目录运行 <b>python app.py</b><br><span class="err-text">' + escapeHtml(err.message) + '</span></div>';
      setSvcStatus('bad');
    })
    .finally(function () {
      btn.disabled = false;
      btn.classList.remove('loading');
      btn.querySelector('.txt').textContent = '开始预测';
    });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, function (c) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
  });
}

function probCard(tag, data) {
  var label = data.label;
  var conf = data.confidence;
  var pNeg = data.probs[0], pPos = data.probs[1];
  var color = label === '正向' ? '#389e0d' : '#cf1322';
  return '' +
    '<div class="res-card">' +
      '<div class="res-model">' + MODEL_TITLE[tag] + '</div>' +
      '<div class="res-head">' +
        '<span class="res-label" style="color:' + color + '">' + label + '</span>' +
        '<span class="res-conf">置信度 ' + (conf * 100).toFixed(1) + '%</span>' +
      '</div>' +
      '<div class="bars">' +
        '<div class="bar-row"><span class="bname">负向</span><div class="bar-track"><div class="bar-fill neg" data-w="' + (pNeg * 100).toFixed(1) + '"></div></div><span class="bval">' + (pNeg * 100).toFixed(1) + '%</span></div>' +
        '<div class="bar-row"><span class="bname">正向</span><div class="bar-track"><div class="bar-fill pos" data-w="' + (pPos * 100).toFixed(1) + '"></div></div><span class="bval">' + (pPos * 100).toFixed(1) + '%</span></div>' +
      '</div>' +
      '<div class="res-note">负向概率 ' + pNeg.toFixed(4) + ' · 正向概率 ' + pPos.toFixed(4) + '</div>' +
    '</div>';
}

function renderResult(body) {
  var result = document.getElementById('result');
  var cards = [];
  if (body.frozen) cards.push(probCard('frozen', body.frozen));
  if (body.full) cards.push(probCard('full', body.full));

  if (cards.length === 2) {
    result.className = 'result compare';
    result.innerHTML = cards.join('');
  } else {
    result.className = 'result';
    result.innerHTML = '<div style="display:flex;flex-direction:column;gap:12px;flex:1">' + cards.join('') + '</div>';
  }
  if (body.elapsed_ms != null) {
    result.insertAdjacentHTML('beforeend', '<div class="res-note">本次推理耗时 ' + body.elapsed_ms + ' ms · 运行设备 ' + escapeHtml(body.device || '') + '</div>');
  }
  setTimeout(function () {
    var fills = result.querySelectorAll('.bar-fill');
    fills.forEach(function (el) { el.style.width = el.getAttribute('data-w') + '%'; });
  }, 60);
}

/* ==================== 外卖评论样本库 ====================
   来源：waimai_10k（https://github.com/SophonPlus/ChineseNlpCorpus）
   11987 条中，先按长度 8–42 字、去除网址/重复标点/乱码筛出候选，
   再用正负词表剔除标签噪声与语义含糊的条目，保留 50 条：正负各 25 条，
   短（≤16 字）18 条 / 中（17–28 字）16 条 / 长（29–42 字）16 条。
   y=1 正向，y=0 负向，为数据集自带标注。 */
var WAIMAI_SAMPLES = [
  { t: '很快，好吃，味道足，量大', y: 1, d: '短' },
  { t: '非常快，态度好。', y: 1, d: '短' },
  { t: '菜味道很棒！送餐很及时！', y: 1, d: '短' },
  { t: '超快！服务好热情', y: 1, d: '短' },
  { t: '挺好吃的。非常喜欢。', y: 1, d: '短' },
  { t: '很满意，味道好，量也多', y: 1, d: '短' },
  { t: '服务很到位，及时联系客户', y: 1, d: '短' },
  { t: '外卖小哥特别热情特别好！～', y: 1, d: '短' },
  { t: '快递小哥态度特别好…辛苦啦谢谢', y: 1, d: '短' },
  { t: '没给吸管,怎么喝奶茶', y: 0, d: '短' },
  { t: '最差餐厅，没有之一', y: 0, d: '短' },
  { t: '太慢了，两个小时', y: 0, d: '短' },
  { t: '很一般,送到家凉了', y: 0, d: '短' },
  { t: '不要定这家，送餐太慢', y: 0, d: '短' },
  { t: '矿泉水订了，没给，服了', y: 0, d: '短' },
  { t: '送的太慢了,将近两个小时', y: 0, d: '短' },
  { t: '饼还好，就是送餐速度太慢了～', y: 0, d: '短' },
  { t: '送餐太慢了，每次都要1个多钟头', y: 0, d: '短' },
  { t: '特别好吃，量特大，而且送餐特别快，特别特别棒', y: 1, d: '中' },
  { t: '味道还不错，红烧肉更软点就更完美啦！', y: 1, d: '中' },
  { t: '东西还可以，但是没有在店里吃的好吃', y: 1, d: '中' },
  { t: '这大雪天的，快递员给力！辛苦快递员了', y: 1, d: '中' },
  { t: '真的非常好，比实体店便宜。定了好多次了', y: 1, d: '中' },
  { t: '外卖小哥速度很快，态度好，东西也好吃，赞', y: 1, d: '中' },
  { t: '百度骑士态度非常好，速度也非常快的送来，大赞', y: 1, d: '中' },
  { t: '个大量足，吃了很撑，太给力了，还会再来！', y: 1, d: '中' },
  { t: '没发票，乱收费，订单没到就被完成了', y: 0, d: '中' },
  { t: '包装太差。全洒了。送到只剩四分之一不到。', y: 0, d: '中' },
  { t: '送餐太慢，每次都超时，商家都在催促', y: 0, d: '中' },
  { t: '量特别大但是超级难吃，一分价钱一分货', y: 0, d: '中' },
  { t: '送餐严重迟到，饮料没有吸管，煎饼已经凉了', y: 0, d: '中' },
  { t: '配送又慢，而且永远都送错地方，看不懂中国字！', y: 0, d: '中' },
  { t: '菜量太少了，喂猫呢，宫保鸡丁外星人炒的吧，太难吃', y: 0, d: '中' },
  { t: '慢的要死，呵呵，两个小时送来还凉了，不能送就别接单。', y: 0, d: '中' },
  { t: '很合口味。女友夸猪蹄好吃。过年期间都不容易。给快递小哥个赞。辛苦。', y: 1, d: '长' },
  { t: '好吃诶,好大一根卷饼,好多肉,真划算,下次还点,辛苦师傅了', y: 1, d: '长' },
  { t: '感谢骑士师傅，辛苦了！回家路上定了餐，到家没多久就收到了！赞', y: 1, d: '长' },
  { t: '味道挺好的，在这要着重表扬送餐大叔，不但速度快，态度还特好好。', y: 1, d: '长' },
  { t: '评价晚了，袋子好高大上，东西也好吃，快递员态度也好，五星好评', y: 1, d: '长' },
  { t: '很满意。味道好好，量还足。送餐好快，谢谢百度外卖的送餐师傅。', y: 1, d: '长' },
  { t: '包装很牛逼啊，挺好吃的，份量也可以，但是想吃饱的话最好配一个其他的东西。', y: 1, d: '长' },
  { t: '稻香村的点心自然不必多说了，就是好吃！外卖小哥服务也非常好～赞\(≧▽≦)/！', y: 1, d: '长' },
  { t: '送晚了，配送员送错地方，面都断了！没嚼劲！汤洒的到处都是！', y: 0, d: '长' },
  { t: '快递师傅很好，可惜饭菜配不上师傅的速度，太难吃，油大，卖相极差，味道也差，绝不再吃。', y: 0, d: '长' },
  { t: '送餐人员素质太差劲，上来一顿吵吵，态度恶劣。下次绝不再订。', y: 0, d: '长' },
  { t: '配送很慢很慢。袋子还破了一个，另一个也是洒一袋子菜汤。无语！', y: 0, d: '长' },
  { t: '多次买了，但是这连续四五次全都洒的很厉害，送餐人员能不能注意一下', y: 0, d: '长' },
  { t: '除了汤，都太油了，吃不饱不说热量还突破天际，汤还撒了点，配送员还迷路', y: 0, d: '长' },
  { t: '难吃的要死，番茄酱在热的东西里面一闷，再加上闷软的生菜产生的味道，令人作呕', y: 0, d: '长' },
  { t: '送过来都已经凉的不能在凉了，你是从冰箱里拿出来的？那麻烦热热可以么？再也不会订', y: 0, d: '长' }
];

function fillInput(text, cardEl) {
  var ta = document.getElementById('review');
  if (!ta) return;
  ta.value = text;
  ta.classList.remove('flash');
  void ta.offsetWidth;
  ta.classList.add('flash');
  ta.focus();
  ta.setSelectionRange(text.length, text.length);
  if (cardEl) {
    [].forEach.call(document.querySelectorAll('.sample-card.on'), function (e) { e.classList.remove('on'); });
    cardEl.classList.add('on');
  }
}

function renderSamples() {
  var grid = document.getElementById('sampleGrid');
  if (!grid) return;
  var html = '';
  WAIMAI_SAMPLES.forEach(function (s, i) {
    html += '<button type="button" class="sample-card" data-i="' + i + '">' +
      '<span class="sample-text">' + escapeHtml(s.t) + '</span>' +
      '<span class="sample-meta">' +
        '<span class="tag ' + (s.y === 1 ? 'pos' : 'neg') + '">真实 ' + (s.y === 1 ? '正向' : '负向') + '</span>' +
        '<span class="sample-len">' + s.t.length + ' 字 · ' + s.d + '句</span>' +
      '</span></button>';
  });
  grid.innerHTML = html;

  grid.addEventListener('click', function (e) {
    var card = e.target.closest('.sample-card');
    if (!card) return;
    var s = WAIMAI_SAMPLES[Number(card.getAttribute('data-i'))];
    fillInput(s.t, card);
    var row = document.querySelector('.demo-row');
    if (row) row.scrollIntoView({ behavior: 'smooth', block: 'center' });
    predict();
  });

  var rnd = document.getElementById('sampleRandom');
  if (rnd) rnd.addEventListener('click', function () {
    var row = document.querySelector('.demo-row');
    var show = function (text, card) {
      fillInput(text, card);
      if (row) row.scrollIntoView({ behavior: 'smooth', block: 'center' });
      predict();
    };
    var fallback = function () {
      var i = Math.floor(Math.random() * WAIMAI_SAMPLES.length);
      show(WAIMAI_SAMPLES[i].t, grid.querySelector('.sample-card[data-i="' + i + '"]'));
    };
    rnd.disabled = true;
    fetch('/api/random', { cache: 'no-store' })
      .then(function (r) { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
      .then(function (d) { if (!d || !d.text) throw new Error('empty'); show(d.text, null); })
      .catch(fallback)
      .then(function () { rnd.disabled = false; });
  });
}

/* ==================== Canvas 绘图工具 ==================== */
function setupCanvas(cv, cssH) {
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  var cssW = cv.parentElement.clientWidth;
  cv.width = Math.round(cssW * dpr);
  cv.height = Math.round(cssH * dpr);
  cv.style.height = cssH + 'px';
  var ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx: ctx, W: cssW, H: cssH };
}
function fontOf(size, weight) {
  return (weight || 400) + ' ' + size + 'px system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif';
}

function drawResults() {
  var cv = document.getElementById('chartResults');
  if (!cv || !INFO) return;
  var g = setupCanvas(cv, 300);
  var ctx = g.ctx, W = g.W, H = g.H;
  ctx.clearRect(0, 0, W, H);
  var ml = 52, mr = 18, mt = 40, mb = 46;
  var pw = W - ml - mr, ph = H - mt - mb;

  var groups = [
    { key: 'b1', label: '词 TF-IDF + LR' },
    { key: 'b2', label: '字符 n-gram + SVC' },
    { key: 'frozen', label: 'BERT 冻结骨干' },
    { key: 'full', label: 'BERT 全参微调' }
  ];
  var series = [
    { key: 'acc', label: 'Accuracy', color: '#1677ff' },
    { key: 'f1', label: 'Macro-F1', color: '#13a8a8' }
  ];

  for (var t = 0; t <= 4; t++) {
    var v = t / 4;
    var y = mt + ph - v * ph;
    ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(W - mr, y);
    ctx.strokeStyle = t === 0 ? '#d9d9d9' : '#f0f0f0';
    ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = '#8c8c8c'; ctx.font = fontOf(11); ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(2), ml - 8, y + 4);
  }
  ctx.strokeStyle = '#d9d9d9';
  ctx.beginPath(); ctx.moveTo(ml, mt); ctx.lineTo(ml, mt + ph); ctx.stroke();

  var lx = ml + 4, ly = 18;
  ctx.textAlign = 'left';
  for (var s = 0; s < series.length; s++) {
    ctx.fillStyle = series[s].color;
    ctx.fillRect(lx, ly - 8, 9, 9);
    ctx.fillStyle = '#595959'; ctx.font = fontOf(12, 500);
    ctx.fillText(series[s].label, lx + 14, ly + 1);
    lx += 108;
  }

  var gw = pw / groups.length;
  var bw = Math.min(34, gw / 4);
  for (var gi = 0; gi < groups.length; gi++) {
    var cx = ml + gw * gi + gw / 2;
    for (var si = 0; si < series.length; si++) {
      var val = INFO.models[groups[gi].key][series[si].key];
      var bh = val * ph;
      var x = cx - bw - 4 + si * (bw + 8);
      var y0 = mt + ph;
      ctx.fillStyle = series[si].color;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(x, y0 - bh, bw, bh);
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#1f1f1f'; ctx.font = fontOf(10, 600); ctx.textAlign = 'center';
      ctx.fillText(val.toFixed(3), x + bw / 2, y0 - bh - 5);
    }
    ctx.fillStyle = '#595959'; ctx.font = fontOf(12); ctx.textAlign = 'center';
    ctx.fillText(groups[gi].label, cx, mt + ph + 22);
  }
}

function drawConfusion(modelKey) {
  var cv = document.getElementById('chartCM');
  if (!cv || !INFO) return;
  var g = setupCanvas(cv, 240);
  var ctx = g.ctx, W = g.W, H = g.H;
  ctx.clearRect(0, 0, W, H);
  var m = INFO.confusion[modelKey];
  var total = 0, mx = 0;
  for (var i = 0; i < 2; i++) for (var j = 0; j < 2; j++) {
    total += m[i][j]; if (m[i][j] > mx) mx = m[i][j];
  }
  var left = 76, top = 34, right = 16, bottom = 44;
  var cellW = Math.min((W - left - right) / 2, 130);
  var cellH = Math.min((H - top - bottom) / 2, 84);
  var ox = left + (W - left - right - cellW * 2) / 2;

  ctx.fillStyle = '#8c8c8c'; ctx.font = fontOf(11, 500); ctx.textAlign = 'center';
  ctx.fillText('预测 负向', ox + cellW / 2, top - 12);
  ctx.fillText('预测 正向', ox + cellW * 1.5, top - 12);
  ctx.save(); ctx.translate(20, top + cellH); ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center'; ctx.fillText('真实标签', 0, 0); ctx.restore();
  ctx.textAlign = 'right';
  ctx.fillText('真实 负向', ox - 10, top + cellH / 2 + 4);
  ctx.fillText('真实 正向', ox - 10, top + cellH * 1.5 + 4);

  for (var r = 0; r < 2; r++) {
    for (var c = 0; c < 2; c++) {
      var x = ox + c * cellW, y = top + r * cellH;
      var ratio = mx > 0 ? m[r][c] / mx : 0;
      if (r === c) ctx.fillStyle = 'rgba(22,119,255,' + (0.18 + 0.62 * ratio) + ')';
      else ctx.fillStyle = 'rgba(140,140,140,' + (0.10 + 0.45 * ratio) + ')';
      ctx.fillRect(x + 3, y + 3, cellW - 6, cellH - 6);
      ctx.fillStyle = ratio > 0.5 ? '#ffffff' : '#1f1f1f';
      ctx.font = fontOf(16, 700); ctx.textAlign = 'center';
      ctx.fillText(String(m[r][c]), x + cellW / 2, y + cellH / 2 + 2);
      ctx.fillStyle = ratio > 0.5 ? 'rgba(255,255,255,.85)' : '#8c8c8c';
      ctx.font = fontOf(10.5);
      ctx.fillText((m[r][c] / total * 100).toFixed(1) + '%', x + cellW / 2, y + cellH / 2 + 18);
    }
  }
  ctx.fillStyle = '#bfbfbf'; ctx.font = fontOf(10.5); ctx.textAlign = 'center';
  ctx.fillText('合计样本 ' + total + ' 条', W / 2, H - 12);
}

function drawLine(cv, seriesList, yMin, yMax, yTitle, xLabels) {
  if (!cv || !INFO) return;
  var g = setupCanvas(cv, 240);
  var ctx = g.ctx, W = g.W, H = g.H;
  ctx.clearRect(0, 0, W, H);
  var ml = 66, mr = 18, mt = 22, mb = 34;
  var pw = W - ml - mr, ph = H - mt - mb;

  ctx.font = fontOf(10.5);
  for (var t = 0; t <= 4; t++) {
    var v = yMin + (yMax - yMin) * t / 4;
    var y = mt + ph - ph * t / 4;
    ctx.beginPath(); ctx.moveTo(ml, y); ctx.lineTo(W - mr, y);
    ctx.strokeStyle = t === 0 ? '#d9d9d9' : '#f0f0f0'; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = '#8c8c8c'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(2), ml - 8, y + 4);
  }
  ctx.strokeStyle = '#d9d9d9';
  ctx.beginPath(); ctx.moveTo(ml, mt); ctx.lineTo(ml, mt + ph); ctx.stroke();

  var n = xLabels.length;
  for (var i = 0; i < n; i++) {
    var x = ml + (pw * (n === 1 ? 0.5 : i / (n - 1)));
    ctx.fillStyle = '#bfbfbf'; ctx.font = fontOf(10.5);
    ctx.textAlign = (i === 0) ? 'left' : (i === n - 1 ? 'right' : 'center');
    ctx.fillText(xLabels[i], x, mt + ph + 18);
  }

  var colors = ['#1677ff', '#13a8a8'];
  for (var s = 0; s < seriesList.length; s++) {
    var arr = seriesList[s].data;
    ctx.strokeStyle = colors[s % colors.length];
    ctx.fillStyle = colors[s % colors.length];
    ctx.lineWidth = 2; ctx.beginPath();
    for (var p = 0; p < arr.length; p++) {
      var px = ml + (pw * (n === 1 ? 0.5 : p / (n - 1)));
      var py = mt + ph - ((arr[p] - yMin) / (yMax - yMin)) * ph;
      if (p === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
    for (var q = 0; q < arr.length; q++) {
      var qx = ml + (pw * (n === 1 ? 0.5 : q / (n - 1)));
      var qy = mt + ph - ((arr[q] - yMin) / (yMax - yMin)) * ph;
      ctx.beginPath(); ctx.arc(qx, qy, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#1f1f1f'; ctx.font = fontOf(10.5, 600);
      if (q === 0) {                     // 首点标签右移，避开纵轴刻度
        ctx.textAlign = 'left';
        ctx.fillText(arr[q].toFixed(3), qx + 8, qy - 8);
      } else {
        ctx.textAlign = 'center';
        ctx.fillText(arr[q].toFixed(3), qx, qy - 10);
      }
      ctx.fillStyle = colors[s % colors.length];
    }
  }
  ctx.save(); ctx.translate(14, mt + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = '#8c8c8c'; ctx.font = fontOf(11); ctx.textAlign = 'center';
  ctx.fillText(yTitle, 0, 0); ctx.restore();
}

/* ==================== 结果表格 ==================== */
function renderTable() {
  if (!INFO) return;
  var tbody = document.querySelector('#resTable tbody');
  if (!tbody) return;
  var order = ['b1', 'b2', 'frozen', 'full'];
  var bestF1 = -1, bestKey = '';
  order.forEach(function (k) { if (INFO.models[k].f1 > bestF1) { bestF1 = INFO.models[k].f1; bestKey = k; } });
  var html = '';
  order.forEach(function (k) {
    var r = INFO.models[k];
    html += '<tr class="' + (k === bestKey ? 'best' : '') + '">' +
      '<td>' + r.name + (k === bestKey ? ' ★' : '') + '</td>' +
      '<td class="num">' + r.acc.toFixed(4) + '</td>' +
      '<td class="num">' + (r.precision != null ? r.precision.toFixed(4) : '—') + '</td>' +
      '<td class="num">' + (r.recall != null ? r.recall.toFixed(4) : '—') + '</td>' +
      '<td class="num">' + r.f1.toFixed(4) + '</td></tr>';
  });
  tbody.innerHTML = html;
}

function renderLenTable() {
  if (!INFO || !INFO.len_bins) return;
  var tbody = document.querySelector('#lenTable tbody');
  if (!tbody) return;
  var order = ['b1', 'b2', 'frozen', 'full'];
  var html = '';
  INFO.len_bins.forEach(function (row) {
    html += '<tr><td>' + row.bucket + '</td><td class="num">' + row.n + '</td>';
    order.forEach(function (k) {
      var v = row[k];
      html += '<td class="num">' + (v != null ? (v * 100).toFixed(1) + '%' : '—') + '</td>';
    });
    html += '</tr>';
  });
  tbody.innerHTML = html;
}

function renderGridTable() {
  if (!INFO || !INFO.grid) return;
  var tbody = document.querySelector('#gridTable tbody');
  if (!tbody) return;
  var html = '';
  INFO.grid.forEach(function (row) {
    html += '<tr><td>' + row.scope + '</td><td class="num">' + row.lr + '</td>' +
      '<td class="num">' + row.acc + '</td><td class="num">' + row.f1 + '</td></tr>';
  });
  tbody.innerHTML = html;
}

function updateCMInfo() {
  if (!INFO) return;
  var r = INFO.models[curCM];
  var map = { cmAcc: 'acc', cmF1: 'f1', cmP: 'precision', cmR: 'recall' };
  Object.keys(map).forEach(function (id) {
    var el = document.getElementById(id);
    if (!el) return;
    var v = r[map[id]];
    el.textContent = v != null ? v.toFixed(4) : '—';
  });
}

function renderComplex() {
  if (!INFO) return;
  var body = document.getElementById('complexBody');
  if (!body) return;
  var b1 = INFO.models.b1, b2 = INFO.models.b2;
  var f = INFO.models.frozen, fu = INFO.models.full;
  function fmt(n) { return n.toLocaleString('en-US'); }
  var rows = [
    ['模型规模',
      fmt(b1.features) + ' 维',
      fmt(b2.features) + ' 维',
      fmt(f.total_params) + '（可训练 ' + fmt(f.trainable_params) + '）',
      fmt(fu.total_params) + '（全部可训练）'],
    ['训练耗时',
      b1.fit_s.toFixed(2) + ' s 拟合',
      b2.vec_s.toFixed(1) + ' s 向量化 + ' + b2.fit_s.toFixed(2) + ' s 拟合',
      f.train_time_s.toFixed(1) + ' s',
      fu.train_time_s.toFixed(1) + ' s'],
    ['训练峰值显存',
      '— （CPU）', '— （CPU）',
      f.peak_mem_gb.toFixed(2) + ' GB',
      fu.peak_mem_gb.toFixed(2) + ' GB'],
    ['单样本推理耗时',
      b1.infer_ms.toFixed(3) + ' ms',
      b2.infer_ms.toFixed(3) + ' ms',
      f.infer_ms.toFixed(3) + ' ms',
      fu.infer_ms.toFixed(3) + ' ms'],
    ['单样本 FLOPs', '—', '—', INFO.flops, INFO.flops]
  ];
  var html = '';
  rows.forEach(function (row) {
    html += '<tr><td>' + row[0] + '</td>';
    for (var i = 1; i < row.length; i++) html += '<td class="num">' + row[i] + '</td>';
    html += '</tr>';
  });
  body.innerHTML = html;
}

function redrawAll() {
  drawResults();
  drawConfusion(curCM);
  drawLine(document.getElementById('chartLoss'),
    [{ data: INFO.curves.frozen.loss }, { data: INFO.curves.full.loss }],
    0, 0.75, '训练损失', ['Epoch 1', 'Epoch 2', 'Epoch 3']);
  drawLine(document.getElementById('chartF1'),
    [{ data: INFO.curves.frozen.f1 }, { data: INFO.curves.full.f1 }],
    0.6, 0.97, '验证集 Macro-F1', ['Epoch 1', 'Epoch 2', 'Epoch 3']);
}

/* ==================== 页面初始化 ==================== */
function bindDemo() {
  var btn = document.getElementById('predictBtn');
  var ta = document.getElementById('review');
  if (!btn || !ta) return;

  btn.addEventListener('click', predict);
  ta.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { predict(); return; }
    // 空输入时按 Tab：把 placeholder 里的示例句填进输入框；有内容时 Tab 仍是切换焦点
    if (e.key === 'Tab' && !e.shiftKey && !e.altKey && !e.ctrlKey && !e.metaKey
        && ta.value.trim() === '' && ta.getAttribute('data-default')) {
      e.preventDefault();
      ta.value = ta.getAttribute('data-default');
      ta.classList.remove('flash');
      void ta.offsetWidth;           // 重排以重放动画
      ta.classList.add('flash');
      ta.focus();
      ta.setSelectionRange(ta.value.length, ta.value.length);
      return;
    }
  });

  var ex = document.getElementById('examples');
  if (ex) ex.addEventListener('click', function (e) {
    var t = e.target;
    if (t.tagName === 'BUTTON') { ta.value = t.getAttribute('data-t'); ta.focus(); predict(); }
  });

  var mt = document.getElementById('modelTabs');
  if (mt) mt.addEventListener('click', function (e) {
    var t = e.target;
    if (t.tagName !== 'BUTTON') return;
    [].forEach.call(this.querySelectorAll('button'), function (b) { b.classList.remove('on'); });
    t.classList.add('on');
    curModel = t.getAttribute('data-m');
  });
}

function bindResults() {
  var tabs = document.getElementById('cmTabs');
  if (tabs) tabs.addEventListener('click', function (e) {
    var t = e.target;
    if (t.tagName !== 'BUTTON') return;
    [].forEach.call(this.querySelectorAll('button'), function (b) { b.classList.remove('on'); });
    t.classList.add('on');
    curCM = t.getAttribute('data-m');
    drawConfusion(curCM);
    updateCMInfo();
  });

  var resizeTimer = null;
  window.addEventListener('resize', function () {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () { if (INFO) redrawAll(); }, 160);
  });
}

document.addEventListener('DOMContentLoaded', function () {
  bindDemo();
  bindResults();
  renderSamples();

  fetch(API_BASE + '/api/info')
    .then(function (res) { return res.json(); })
    .then(function (data) {
      INFO = data;
      setSvcStatus('ok');
      renderTable();
      renderLenTable();
      renderGridTable();
      updateCMInfo();
      renderComplex();
      if (document.getElementById('chartResults') || document.getElementById('chartLoss')) redrawAll();
    })
    .catch(function () {
      setSvcStatus('bad');
      var tbody = document.querySelector('#resTable tbody');
      if (tbody) tbody.innerHTML = '<tr><td colspan="5">实验指标加载失败，请确认 app.py 已启动</td></tr>';
    });
});
