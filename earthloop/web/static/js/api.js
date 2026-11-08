// Server API wrapper. Every fetch goes through here.
const J = { 'Content-Type': 'application/json' };

async function req(url, opt) {
  const r = await fetch(url, opt);
  const text = await r.text();
  let body;
  try { body = text ? JSON.parse(text) : null; } catch { body = { raw: text }; }
  if (!r.ok) throw Object.assign(new Error(body?.error || r.statusText), { status: r.status, body });
  return body;
}

export const api = {
  config:   ()            => req('/api/config'),
  i18n:     ()            => req('/api/i18n'),
  state:    ()            => req('/api/state'),
  scene:    ()            => req('/api/scene'),
  channels: ()            => req('/api/channels'),
  channel:  (id)          => req('/api/channel/' + encodeURIComponent(id)),
  logs:     (after = 0)   => req('/api/logs?after=' + after),
  assets:   ()            => req('/api/assets'),
  job:      ()            => req('/api/job'),
  strategies: ()          => req('/api/strategies'),
  machines: ()            => req('/api/machines'),
  setMachine: (kind)      => req('/api/machine',
                { method: 'POST', headers: J, body: JSON.stringify({ kind }) }),
  setStrategy: (key)      => req('/api/strategy',
                { method: 'POST', headers: J, body: JSON.stringify({ key }) }),

  sim:      (action, value) => req('/api/sim',
                { method: 'POST', headers: J, body: JSON.stringify({ action, value }) }),
  mode:     (mode)        => req('/api/mode',
                { method: 'POST', headers: J, body: JSON.stringify({ mode }) }),
  plan:     (patch)       => req('/api/plan',
                { method: 'POST', headers: J, body: JSON.stringify(patch) }),
  safety:   (patch)       => req('/api/safety',
                { method: 'POST', headers: J, body: JSON.stringify(patch) }),
  control:  (mode)        => req('/api/control',
                { method: 'POST', headers: J, body: JSON.stringify({ mode }) }),
  runJob:   (stage, params = {}) => req('/api/job',
                { method: 'POST', headers: J, body: JSON.stringify({ stage, params }) }),
};
