'use strict';

// Potato Inference Engine · WebUI
// 零依赖，直接打 OpenAI 兼容接口；流式用 fetch + ReadableStream 解析 SSE。

const $ = (id) => document.getElementById(id);

const state = {
  history: [],        // {role, content}
  busy: false,
  abort: null,
  model: 'pie',
};

// ---------------------------------------------------------------- 小工具

function setStatus(kind, text) {
  const dot = $('dot');
  dot.className = 'dot ' + (kind || '');
  $('status-text').textContent = text;
}

function fmt(n, d = 2) {
  return Number(n).toFixed(d);
}

function nowMeta(r) {
  const parts = [];
  if (r.nPrompt) parts.push(`prompt ${r.nPrompt}`);
  if (r.nGen) parts.push(`${r.nGen} tok`);
  if (r.seconds > 0) parts.push(`${fmt(r.seconds)} s`);
  if (r.nGen > 0 && r.seconds > 0) parts.push(`${fmt(r.nGen / r.seconds)} tok/s`);
  if (r.finish) parts.push(r.finish);
  return parts.join(' · ');
}

// ---------------------------------------------------------------- 渲染

function renderEmpty() {
  const box = $('messages');
  if (state.history.length === 0) {
    box.innerHTML =
      '<div class="empty">' +
      '<b>🥔 Potato Inference Engine</b><br>' +
      '本地推理 · 双卡专家流式<br>' +
      '输入消息开始对话' +
      '</div>';
    return true;
  }
  return false;
}

function appendMessage(role, text) {
  const box = $('messages');
  if (renderEmpty()) box.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  const who = document.createElement('div');
  who.className = 'who';
  who.textContent = role === 'user' ? '🧑' : '🥔';
  const body = document.createElement('div');
  body.className = 'body';
  const t = document.createElement('div');
  t.className = 'text';
  t.textContent = text;
  const meta = document.createElement('div');
  meta.className = 'meta';
  body.appendChild(t);
  body.appendChild(meta);
  el.appendChild(who);
  el.appendChild(body);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return { textEl: t, metaEl: meta };
}

// ---------------------------------------------------------------- 参数

function readOptions() {
  const stopRaw = $('stop').value.trim();
  const stop = stopRaw
    ? stopRaw.split(',').map((s) => s.trim()).filter(Boolean)
    : [];
  const seed = Number($('seed').value || 0);
  return {
    temperature: Number($('temperature').value),
    top_p: Number($('top_p').value),
    top_k: Number($('top_k').value || 0),
    repetition_penalty: Number($('repetition_penalty').value),
    max_tokens: Number($('max_tokens').value || 256),
    seed: seed > 0 ? seed : 0,
    stop: stop,
    stream: $('stream').checked,
  };
}

function bindSliders() {
  const pairs = ['temperature', 'top_p', 'repetition_penalty'];
  for (const id of pairs) {
    const el = $(id);
    const out = $(id + '-v');
    const sync = () => {
      out.textContent = fmt(el.value, 2);
    };
    el.addEventListener('input', sync);
    sync();
  }
}

function buildMessages() {
  const msgs = [];
  const sys = $('system').value.trim();
  if (sys) msgs.push({ role: 'system', content: sys });
  for (const m of state.history) msgs.push(m);
  return msgs;
}

// ---------------------------------------------------------------- 发送

async function send() {
  if (state.busy) return;
  const input = $('input');
  const content = input.value.trim();
  if (!content) return;

  input.value = '';
  input.style.height = 'auto';
  state.history.push({ role: 'user', content: content });
  appendMessage('user', content);

  const opt = readOptions();
  const target = appendMessage('assistant', '');
  target.textEl.classList.add('cursor');

  state.busy = true;
  $('send').disabled = true;
  $('stop-gen').hidden = false;
  setStatus('busy', '生成中…');

  const controller = new AbortController();
  state.abort = controller;
  const t0 = performance.now();
  let acc = '';
  let nGen = 0;
  let finish = '';

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: state.model,
        messages: buildMessages(),
        temperature: opt.temperature,
        top_p: opt.top_p,
        top_k: opt.top_k,
        repetition_penalty: opt.repetition_penalty,
        max_tokens: opt.max_tokens,
        seed: opt.seed,
        stop: opt.stop,
        stream: opt.stream,
      }),
    });

    if (!res.ok) {
      let detail = '';
      try {
        const j = await res.json();
        detail = j?.error?.message || JSON.stringify(j);
      } catch {
        detail = await res.text();
      }
      throw new Error(`HTTP ${res.status}: ${detail}`);
    }

    if (opt.stream) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const chunk = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          for (const line of chunk.split('\n')) {
            if (!line.startsWith('data:')) continue;
            const payload = line.slice(5).trim();
            if (payload === '[DONE]') continue;
            let j;
            try {
              j = JSON.parse(payload);
            } catch {
              continue;
            }
            if (j.error) throw new Error(j.error.message || '服务端错误');
            const ch = j.choices && j.choices[0];
            if (!ch) continue;
            if (ch.delta && typeof ch.delta.content === 'string') {
              acc += ch.delta.content;
              nGen += 1;
              target.textEl.textContent = acc;
              $('messages').scrollTop = $('messages').scrollHeight;
            }
            if (ch.finish_reason) finish = ch.finish_reason;
          }
        }
      }
    } else {
      const j = await res.json();
      if (j.error) throw new Error(j.error.message || '服务端错误');
      const ch = j.choices && j.choices[0];
      acc = ch?.message?.content || '';
      nGen = j.usage?.completion_tokens || 0;
      finish = ch?.finish_reason || '';
      target.textEl.textContent = acc;
    }

    const seconds = (performance.now() - t0) / 1000;
    target.metaEl.textContent = nowMeta({
      nGen,
      seconds,
      finish,
      nPrompt: null,
    });

    state.history.push({ role: 'assistant', content: acc });
    setStatus('ok', '就绪');
  } catch (e) {
    if (e.name === 'AbortError') {
      target.metaEl.textContent = '（已停止）';
      if (acc) state.history.push({ role: 'assistant', content: acc });
      setStatus('ok', '就绪');
    } else {
      target.textEl.classList.add('error');
      target.textEl.textContent = acc || ('出错：' + e.message);
      target.metaEl.textContent = '';
      setStatus('err', '错误');
      console.error(e);
    }
  } finally {
    target.textEl.classList.remove('cursor');
    state.busy = false;
    state.abort = null;
    $('send').disabled = false;
    $('stop-gen').hidden = true;
    refreshStats();
  }
}

// ---------------------------------------------------------------- 统计

let lastForwards = null;
let lastElapsed = null;

async function refreshStats() {
  try {
    const r = await fetch('/v1/pie/stats');
    const j = await r.json();
    state.model = j.model || state.model;
    const bits = [];
    bits.push(`vocab ${j.vocab_size}`);
    bits.push(`max_seq ${j.max_seq}`);
    if (j.tokens_per_second > 0) {
      bits.push(`上次 ${fmt(j.tokens_per_second)} tok/s`);
    }
    // 引擎累计吞吐（跨请求）
    if (lastForwards !== null && lastElapsed !== null) {
      const dF = j.forwards - lastForwards;
      const dT = j.engine_seconds - lastElapsed;
      if (dF > 0 && dT > 0) {
        bits.push(`累计 ${fmt(dT / dF)} s/token`);
      }
    }
    lastForwards = j.forwards;
    lastElapsed = j.engine_seconds;
    $('model-info').textContent = bits.join(' · ');
  } catch {
    /* 忽略 */
  }
}

async function probe() {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    if (j.status === 'ok') {
      setStatus('ok', '就绪');
    } else {
      setStatus('busy', '加载中');
    }
    await refreshStats();
  } catch {
    setStatus('err', '无法连接');
  }
}

// ---------------------------------------------------------------- 初始化

function boot() {
  bindSliders();

  $('composer').addEventListener('submit', (e) => {
    e.preventDefault();
    send();
  });

  const input = $('input');
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 180) + 'px';
  });

  $('stop-gen').addEventListener('click', () => {
    if (state.abort) state.abort.abort();
  });

  $('clear').addEventListener('click', () => {
    if (state.busy) return;
    state.history = [];
    $('messages').innerHTML = '';
    renderEmpty();
  });

  renderEmpty();
  probe();
  setInterval(probe, 5000);
}

boot();
