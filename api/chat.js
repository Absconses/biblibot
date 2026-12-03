// Proxy du chatbot : le navigateur envoie une requête au format Anthropic
// (system, messages, max_tokens, temperature).
// - Si GEMINI_API_KEY est défini : la requête est traduite pour Google Gemini.
// - Sinon, ou si Gemini échoue et que ANTHROPIC_API_KEY est défini : Anthropic (Claude).
// La réponse renvoyée au navigateur est toujours au format Anthropic.

const GEMINI_MODELS = (process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite,gemini-2.5-flash-lite,gemini-2.5-flash')
  .split(',').map(s => s.trim()).filter(Boolean);

function systemText(system) {
  if (!system) return '';
  if (typeof system === 'string') return system;
  return system.map(b => b.text || '').join('\n\n');
}

function contentText(content) {
  if (typeof content === 'string') return content;
  return (content || []).map(b => b.text || '').join('\n');
}

function errorResponse(status, type, message) {
  return { status, body: { type: 'error', error: { type, message } } };
}

async function callGemini(body, key) {
  const payload = {
    systemInstruction: { parts: [{ text: systemText(body.system) }] },
    contents: (body.messages || []).map(m => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: contentText(m.content) }]
    })),
    generationConfig: {
      // marge pour les modèles qui « réfléchissent » avant de répondre
      maxOutputTokens: Math.max(2048, (body.max_tokens || 1000) * 2),
      temperature: body.temperature ?? 0.4
    }
  };

  let last = errorResponse(500, 'api_error', 'Aucun modèle Gemini disponible');
  for (const model of GEMINI_MODELS) {
    const resp = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
        body: JSON.stringify(payload)
      }
    );
    let data;
    try { data = await resp.json(); } catch { data = {}; }

    if (resp.ok) {
      const cand = data.candidates?.[0];
      const text = (cand?.content?.parts || [])
        .filter(p => p.text && !p.thought)
        .map(p => p.text).join('');
      if (text) {
        return { status: 200, body: { type: 'message', role: 'assistant', model, content: [{ type: 'text', text }] } };
      }
      const reason = data.promptFeedback?.blockReason || cand?.finishReason || 'vide';
      return errorResponse(400, 'blocked_response', 'Réponse Gemini vide (' + reason + ')');
    }

    const msg = data.error?.message || ('HTTP ' + resp.status);
    console.error('Gemini error', model, resp.status, msg);
    if (resp.status === 404) { last = errorResponse(404, 'not_found_error', msg); continue; } // modèle inconnu : on essaie le suivant
    if (resp.status === 429) {
      const daily = /per ?day|PerDay|daily/i.test(msg);
      last = errorResponse(429, daily ? 'daily_quota_error' : 'rate_limit_error', msg);
      if (daily) continue; // quota du jour épuisé pour ce modèle : on essaie le suivant
      return last;
    }
    if (resp.status >= 500) return errorResponse(resp.status, 'overloaded_error', msg);
    return errorResponse(resp.status, 'invalid_request_error', msg);
  }
  return last;
}

async function callAnthropic(body, key) {
  const resp = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': key,
      'anthropic-version': '2023-06-01'
    },
    body: JSON.stringify(body)
  });
  let data;
  try { data = await resp.json(); } catch { data = { type: 'error', error: { type: 'api_error', message: 'HTTP ' + resp.status } }; }
  return { status: resp.status, body: data };
}

export default async function handler(req, res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');

  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'POST') return res.status(405).json({ error: 'Method Not Allowed' });

  const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
  const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
  if (!GEMINI_API_KEY && !ANTHROPIC_API_KEY) {
    return res.status(500).json({ type: 'error', error: { type: 'config_error', message: 'Clé API manquante' } });
  }

  try {
    let result;
    if (GEMINI_API_KEY) {
      result = await callGemini(req.body, GEMINI_API_KEY);
      if (result.status !== 200 && ANTHROPIC_API_KEY) {
        const backup = await callAnthropic(req.body, ANTHROPIC_API_KEY);
        if (backup.status === 200) result = backup;
      }
    } else {
      result = await callAnthropic(req.body, ANTHROPIC_API_KEY);
    }
    return res.status(result.status).json(result.body);
  } catch (e) {
    return res.status(500).json({ type: 'error', error: { type: 'api_error', message: e.message } });
  }
}
