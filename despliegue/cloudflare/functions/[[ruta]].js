// Cloudflare Pages Function: minero-forestal.pages.dev reenvía cada visita a la dirección guardada en KV
// (clave "url"): la app en Azure (subir_azure.sh) o, mientras compartir.sh esté abierto, el túnel del PC.
const APAGADO = `<!DOCTYPE html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Buscador · minería y forestal</title>
<body style="margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1612;color:#eef3ef;font:17px/1.6 system-ui,sans-serif;text-align:center;padding:24px">
<div><h1 style="font-size:32px;margin:0 0 8px">El buscador está apagado</h1>
<p style="margin:0;color:#b7c4bc">El servidor no respondió.<br>Vuelve a intentarlo en unos minutos.</p></div></body></html>`;

const apagado = () => new Response(APAGADO, { status: 503, headers: { "content-type": "text/html; charset=utf-8" } });

export async function onRequestGet({ request, env }) {
  const destino = await env.TUNEL.get("url");
  if (!destino) return apagado();
  const u = new URL(request.url);
  try {
    const r = await fetch(new URL(u.pathname + u.search, destino), { headers: { accept: request.headers.get("accept") || "*/*" } });
    if (r.status >= 520) return apagado();  // 52x/530: el túnel ya no responde
    return new Response(r.body, { status: r.status, headers: r.headers });
  } catch {
    return apagado();
  }
}
