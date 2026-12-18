export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`/api${path}`, { ...init, headers: { "content-type": "application/json", ...(init?.headers || {}) } });
  if (!r.ok) {
    let msg = `${r.status}`;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return r.json();
}
export const post = <T = any>(path: string, body: unknown) => api<T>(path, { method: "POST", body: JSON.stringify(body) });

export function money(k?: number | null, digits = 1) {
  if (k === null || k === undefined || Number.isNaN(k)) return "n/a";
  const v = k * 1000; const a = Math.abs(v);
  if (a >= 1e9) return `${v < 0 ? "-" : ""}$${(a / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${v < 0 ? "-" : ""}$${(a / 1e6).toFixed(digits)}M`;
  return `${v < 0 ? "-" : ""}$${(a / 1e3).toFixed(0)}K`;
}
export const num = (v?: number | null, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : v.toLocaleString(undefined, { maximumFractionDigits: d }));
export const pct = (v?: number | null, d = 1) => (v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(d)}%`);

export type Status = "observed" | "forecast" | "modeled" | "simulated" | "derived" | "assumption";
