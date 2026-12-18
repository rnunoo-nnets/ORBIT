"use client";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import { Wordmark } from "@/components/Logo";
import type { BranchPt, Hex, Marker } from "@/components/MapView";
import { ramp } from "@/components/MapView";
import * as P from "@/components/panels";

const MapView = dynamic(() => import("@/components/MapView"), { ssr: false, loading: () => <div className="grid h-full place-items-center text-ink-400">Loading map…</div> });

export type Intervention = { type: "open" | "close" | "relocate" | "resize" | "competitor_entry"; h3?: string; to_h3?: string; branch_id?: number; format?: string; attract_mult?: number; label?: string };
const TABS = [["overview", "Overview"], ["geo", "Geo"], ["candidates", "Candidates"], ["optimize", "Optimize"], ["twin", "Twin"], ["monitor", "Monitor"], ["copilot", "Copilot"]] as const;
export type Tab = typeof TABS[number][0];
const LOG_LAYERS = new Set(["population", "households", "wac_jobs", "rac_jobs", "business_activity", "dep_k0", "demand_potential_k", "potential_y3_k", "standalone_capture_k"]);

export default function OrbitApp() {
  const [tab, setTab] = useState<Tab>("overview");
  const [banks, setBanks] = useState<any[]>([]);
  const [cert, setCert] = useState<number | null>(3603);
  const [layer, setLayer] = useState("demand_potential_k");
  const [layers, setLayers] = useState<Record<string, any>>({});
  const [view, setView] = useState<{ bbox: [number, number, number, number]; zoom: number } | null>(null);
  const [hexes, setHexes] = useState<Hex[]>([]);
  const [hexMeta, setHexMeta] = useState<any>(null);
  const [overrideHex, setOverrideHex] = useState<{ hexes: Hex[]; label: string } | null>(null);
  const [branches, setBranches] = useState<BranchPt[]>([]);
  const [branchFilter, setBranchFilter] = useState<{ county?: string; service_type?: string; min?: string; max?: string; year?: string }>({});
  const [cell, setCell] = useState<string | null>(null);
  const [branchId, setBranchId] = useState<number | null>(null);
  const [markers, setMarkers] = useState<Marker[]>([]);
  const [interventions, setInterventions] = useState<Intervention[]>([]);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [light, setLight] = useState(false);

  useEffect(() => { api("/banks?limit=300").then(setBanks).catch((e) => setErr(String(e))); api("/h3/layers").then((r) => setLayers(r.layers)).catch(() => {}); }, []);
  useEffect(() => { document.documentElement.classList.toggle("light", light); document.documentElement.classList.toggle("dark", !light); }, [light]);
  useEffect(() => {
    const q = new URLSearchParams({ limit: "5000" });
    if (branchFilter.year) q.set("year", branchFilter.year);
    if (branchFilter.county) q.set("county", branchFilter.county);
    if (branchFilter.service_type) q.set("service_type", branchFilter.service_type);
    if (branchFilter.min) q.set("min_deposits_k", String(Number(branchFilter.min) * 1000));
    if (branchFilter.max) q.set("max_deposits_k", String(Number(branchFilter.max) * 1000));
    api(`/branches?${q}`).then((r) => setBranches(r.items)).catch((e) => setErr(String(e)));
  }, [branchFilter]);

  const res = !view ? 7 : view.zoom < 9.2 ? 7 : view.zoom < 11.3 ? 8 : 9;
  useEffect(() => {
    if (!view) return;
    const [x0, y0, x1, y1] = view.bbox;
    const pad = 0.1 * (x1 - x0);
    const t = setTimeout(() => {
      api(`/h3/layers?layer=${layer}&res=${res}&bbox=${x0 - pad},${y0 - pad},${x1 + pad},${y1 + pad}`).then((r) => { setHexes(r.items); setHexMeta(r); }).catch((e) => setErr(String(e)));
    }, 150);
    return () => clearTimeout(t);
  }, [layer, res, view]);

  const shownHex = overrideHex?.hexes ?? hexes;
  const domain: [number, number] = useMemo(() => {
    if (overrideHex) { const v = overrideHex.hexes.map((h) => h.value).sort((a, b) => a - b); return [v[0] ?? 0, v[Math.floor(v.length * 0.95)] ?? 1]; }
    return hexMeta?.quantiles ? [hexMeta.quantiles.p05, hexMeta.quantiles.p95] : [0, 1];
  }, [hexMeta, overrideHex]);

  const onCellClick = useCallback((h: string) => {
    if (tab === "twin") {
      const pending = interventions.find((i) => i.type === "relocate" && !i.to_h3);
      if (pending) { setInterventions((xs) => xs.map((i) => (i === pending ? { ...i, to_h3: h } : i))); return; }
      setInterventions((xs) => [...xs, { type: "open", h3: h, format: "traditional" }]);
      return;
    }
    setCell(h); setBranchId(null);
  }, [tab, interventions]);
  const onBranchClick = useCallback((b: BranchPt) => {
    if (tab === "twin") { setBranchId(b.branch_id); setCell(null); return; }
    setBranchId(b.branch_id); setCell(null);
  }, [tab]);

  const twinMarkers: Marker[] = useMemo(() => {
    if (tab !== "twin") return [];
    const byId = new Map(branches.map((b) => [b.branch_id, b]));
    const out: Marker[] = [];
    for (const iv of interventions) {
      if ((iv.type === "open" || iv.type === "competitor_entry") && iv.h3) { const [lat, lon] = P.cellCenter(iv.h3); out.push({ lat, lon, kind: iv.type === "open" ? "proposed" : "competitor", label: `${iv.type} ${iv.format || ""}` }); }
      if ((iv.type === "close" || iv.type === "relocate" || iv.type === "resize") && iv.branch_id) { const b = byId.get(iv.branch_id); if (b) out.push({ lat: b.lat, lon: b.lon, kind: iv.type === "close" ? "close" : iv.type === "relocate" ? "relocate_from" : "retain", label: `${iv.type} #${iv.branch_id}` }); }
      if (iv.type === "relocate" && iv.to_h3) { const [lat, lon] = P.cellCenter(iv.to_h3); out.push({ lat, lon, kind: "relocate_to", label: "relocation target" }); }
    }
    return out;
  }, [tab, interventions, branches]);

  const bank = banks.find((b) => b.cert === cert);
  const ctx: P.Ctx = { cert, setCert, bank, banks, setTab, setCell, setBranchId, setMarkers, interventions, setInterventions, excluded, setExcluded, setOverrideHex, branches, layer, setLayer, layers, branchFilter, setBranchFilter, setErr };

  return (
    <div className="flex h-screen flex-col">
      <header className="flex flex-wrap items-center gap-3 border-b border-ink-800 bg-ink-950 px-4 py-2">
        <Link href="/" aria-label="ORBIT home"><Wordmark /></Link>
        <nav className="ml-2 flex flex-wrap gap-1" aria-label="Modules" role="tablist">
          {TABS.map(([k, l]) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => { setTab(k); if (k !== "optimize" && k !== "twin") setMarkers([]); }}
                    className={`rounded-md px-2.5 py-1 text-sm ${tab === k ? "bg-ink-700 text-white" : "text-ink-300 hover:bg-ink-800"}`}>{l}</button>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <label className="label" htmlFor="inst">Institution</label>
          <select id="inst" className="input w-64" value={cert ?? ""} onChange={(e) => setCert(e.target.value ? Number(e.target.value) : null)}>
            <option value="">(none)</option>
            {banks.map((b) => <option key={b.cert} value={b.cert}>{b.bank_name} · {b.branches}</option>)}
          </select>
          <label className="label" htmlFor="mkt">Market</label>
          <select id="mkt" className="input w-40" defaultValue="chicago"><option value="chicago">Chicago metro (IL/IN)</option></select>
          <button className="btn-ghost" onClick={() => setLight((v) => !v)} aria-label="Toggle light mode">{light ? "Dark" : "Light"}</button>
        </div>
      </header>
      {err && <div role="alert" className="flex items-center justify-between bg-rose-900/40 px-4 py-1 text-sm text-rose-200">{err}<button onClick={() => setErr(null)} className="text-xs underline">dismiss</button></div>}
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <aside className="order-2 w-full overflow-y-auto border-ink-800 p-3 md:order-1 md:w-[440px] md:border-r" aria-label="Module panel">
          {tab === "overview" && <P.Overview ctx={ctx} />}
          {tab === "geo" && <P.Geo ctx={ctx} />}
          {tab === "candidates" && <P.Candidates ctx={ctx} />}
          {tab === "optimize" && <P.Optimize ctx={ctx} />}
          {tab === "twin" && <P.Twin ctx={ctx} selectedBranch={branchId} />}
          {tab === "monitor" && <P.Monitor />}
          {tab === "copilot" && <P.Copilot ctx={ctx} />}
        </aside>
        <section className="relative order-1 h-[52vh] flex-1 md:order-2 md:h-auto" aria-label="Map">
          <MapView hexes={shownHex} domain={domain} logScale={overrideHex ? true : LOG_LAYERS.has(layer)} branches={branches} focalCert={cert}
                   markers={[...markers, ...twinMarkers]} onCellClick={onCellClick} onBranchClick={onBranchClick} selectedCell={cell}
                   onView={(bbox, zoom) => setView({ bbox, zoom })} />
          <div className="card absolute bottom-3 left-3 z-10 w-72 p-2 text-[11px] shadow-lg" aria-label="Legend">
            <div className="flex items-center justify-between"><span className="font-medium text-ink-200">{overrideHex?.label ?? layers[layer]?.label ?? layer}</span>
              {overrideHex && <button className="text-orbit-electric underline" onClick={() => setOverrideHex(null)}>clear</button>}</div>
            <div className="mt-1 h-2 rounded" style={{ background: `linear-gradient(90deg, ${[0, .2, .4, .6, .8, 1].map((t) => `rgb(${ramp(t).join(",")})`).join(",")})` }} />
            <div className="mt-0.5 flex justify-between text-ink-400"><span>{P.fmtVal(domain[0], layer)}</span><span>H3 res {overrideHex ? 9 : res}{LOG_LAYERS.has(layer) || overrideHex ? " · log" : ""}</span><span>{P.fmtVal(domain[1], layer)}</span></div>
            {!overrideHex && layers[layer] && <div className="mt-1"><span className={`badge-${P.statusClass(layers[layer].status)}`}>{layers[layer].status.replace(/_/g, " ")}</span></div>}
            <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-ink-400">
              <span><span className="inline-block h-2 w-2 rounded-full bg-orbit-electric" /> {bank ? "selected bank" : "branches"}</span>
              <span><span className="inline-block h-2 w-2 rounded-full bg-slate-300" /> other FDIC branches</span>
              <span className="text-emerald-400">+ open</span><span className="text-rose-400">× close</span><span className="text-sky-400">R relocate</span><span className="text-pink-400">C competitor</span>
            </div>
          </div>
          {(cell || (branchId && tab !== "twin")) && (
            <div className="absolute right-3 top-3 z-10 max-h-[calc(100%-1.5rem)] w-[380px] max-w-[calc(100%-1.5rem)] overflow-y-auto">
              {cell && <P.CellDetail h3={cell} onClose={() => setCell(null)} ctx={ctx} />}
              {branchId && tab !== "twin" && <P.BranchDetail id={branchId} onClose={() => setBranchId(null)} ctx={ctx} />}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
