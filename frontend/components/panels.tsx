"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { cellToLatLng } from "h3-js";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, money, num, pct, post } from "@/lib/api";
import { Badge } from "@/components/Logo";
import type { Hex, Marker } from "@/components/MapView";
import type { Intervention, Tab } from "@/components/OrbitApp";

export type Ctx = {
  cert: number | null; setCert: (c: number | null) => void; bank: any; banks: any[]; setTab: (t: Tab) => void; setCell: (h: string | null) => void;
  setBranchId: (b: number | null) => void; setMarkers: (m: Marker[]) => void; interventions: Intervention[]; setInterventions: (f: any) => void;
  excluded: string[]; setExcluded: (f: any) => void; setOverrideHex: (o: { hexes: Hex[]; label: string } | null) => void; branches: any[];
  layer: string; setLayer: (l: string) => void; layers: Record<string, any>; branchFilter: any; setBranchFilter: (f: any) => void; setErr: (e: string | null) => void;
};
const COUNTIES: [string, string][] = [["17031", "Cook, IL"], ["17043", "DuPage, IL"], ["17089", "Kane, IL"], ["17097", "Lake, IL"], ["17111", "McHenry, IL"], ["17197", "Will, IL"],
  ["17093", "Kendall, IL"], ["17037", "DeKalb, IL"], ["17063", "Grundy, IL"], ["18089", "Lake, IN"], ["18127", "Porter, IN"], ["18073", "Jasper, IN"], ["18111", "Newton, IN"]];
const FORMATS = ["traditional", "small_format", "community", "business_banking", "advisory", "digital_assisted"];
const AX = { stroke: "#7d8cab", fontSize: 10 };
export const cellCenter = (h: string) => cellToLatLng(h) as [number, number];
export const statusClass = (s: string) => (s.startsWith("observed") ? "observed" : s.startsWith("forecast") ? "forecast" : s.startsWith("modeled") ? "modeled" : s.includes("proxy") || s === "derived" ? "derived" : "derived");
export function fmtVal(v: number, layer: string) {
  if (v === undefined || v === null || Number.isNaN(v)) return "";
  if (layer.endsWith("_k")) return money(v);
  if (layer.includes("share") || layer === "completeness") return pct(v, 0);
  if (layer.includes("income")) return `$${Math.round(v / 1000)}k`;
  return num(v, v < 10 ? 1 : 0);
}
const H = ({ t, s, children }: { t: string; s?: any; children?: any }) => (
  <div className="mb-2 flex items-center justify-between"><h2 className="text-sm font-semibold text-white">{t}</h2><div className="flex gap-1">{s}{children}</div></div>
);
const Stat = ({ l, v, s }: { l: string; v: any; s?: any }) => (
  <div className="rounded-lg border border-ink-800 bg-ink-900 p-2"><div className="label">{l}</div><div className="text-base font-semibold text-white">{v}</div>{s && <div className="mt-0.5">{s}</div>}</div>
);
function useApi<T = any>(path: string | null, deps: any[] = []) {
  const [d, setD] = useState<T | null>(null); const [e, setE] = useState<string | null>(null); const [l, setL] = useState(false);
  useEffect(() => { if (!path) { setD(null); return; } setL(true); setE(null); api<T>(path).then(setD).catch((x) => setE(String(x.message || x))).finally(() => setL(false)); }, [path, ...deps]);
  return { d, e, l };
}

/* ---------------- Overview ---------------- */
export function Overview({ ctx }: { ctx: Ctx }) {
  const { d, e } = useApi(`/market/chicago/summary${ctx.cert ? `?cert=${ctx.cert}` : ""}`, [ctx.cert]);
  if (e) return <p className="text-rose-300">{e}</p>;
  if (!d) return <p className="text-ink-400">Loading market summary…</p>;
  const last = d.yearly[d.yearly.length - 1];
  const inst = d.institution;
  const instLast = inst?.yearly?.[inst.yearly.length - 1];
  const fc = inst?.forecast || [];
  const series = [...(inst?.yearly || []).map((r: any) => ({ year: r.year, observed: r.deposits_k / 1e6 })), ...fc.map((r: any) => ({ year: r.year, forecast: r.forecast_k / 1e6, band: [r.lo80_k / 1e6, r.hi80_k / 1e6] }))];
  return (
    <div className="space-y-4">
      <H t="Executive overview" s={<><Badge s="observed" /><Badge s="forecast" /></>} />
      <p className="text-xs text-ink-400">FDIC Summary of Deposits as of {d.sod_as_of} (annual, June 30). Covers FDIC-insured institutions in 13 IL/IN counties.</p>
      <div className="grid grid-cols-2 gap-2">
        <Stat l="Market deposits (SOD)" v={money(last.deposits_k)} s={<Badge s="observed" />} />
        <Stat l="Branches / institutions" v={`${num(last.branches)} / ${last.institutions}`} s={<Badge s="observed" />} />
        <Stat l="Deposit HHI" v={num(last.hhi)} s={<span className="text-[10px] text-ink-400">incl. booking offices</span>} />
        <Stat l="Pop. within 10-min proxy" v={pct(d.access.pop_share_within_10min_proxy)} s={<Badge s="derived" />} />
      </div>
      {inst && (
        <div className="card p-3">
          <H t={ctx.bank?.bank_name || `Cert ${ctx.cert}`} />
          <div className="grid grid-cols-3 gap-2">
            <Stat l="Branches" v={instLast?.branches} /><Stat l="Deposits" v={money(instLast?.deposits_k)} /><Stat l="FDIC-covered share" v={pct(instLast?.share)} />
          </div>
          <div className="mt-3 h-48">
            <ResponsiveContainer><ComposedChart data={series} margin={{ left: -10, right: 5 }}>
              <CartesianGrid stroke="#1b2944" /><XAxis dataKey="year" tick={AX} /><YAxis tick={AX} unit="B" />
              <Tooltip contentStyle={{ background: "#0e1729", border: "1px solid #2a3b5c" }} formatter={(v: any) => (Array.isArray(v) ? v.map((x) => x.toFixed(2)).join("-") : Number(v).toFixed(2)) + "B"} />
              <Area dataKey="band" stroke="none" fill="#8b5cf6" fillOpacity={0.2} name="80% interval (sum of branch bounds)" />
              <Line dataKey="observed" stroke="#38bdf8" dot={false} name="Observed (SOD)" />
              <Line dataKey="forecast" stroke="#a78bfa" strokeDasharray="4 3" dot={false} name="Forecast" />
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </ComposedChart></ResponsiveContainer>
          </div>
          <p className="text-[10px] text-ink-400">{inst.forecast_note}. Forecasts assume trailing 5-year market growth.</p>
        </div>
      )}
      <div className="card p-3">
        <H t="Market trend" s={<Badge s="observed" />} />
        <div className="h-40"><ResponsiveContainer><ComposedChart data={d.yearly} margin={{ left: -10 }}>
          <CartesianGrid stroke="#1b2944" /><XAxis dataKey="year" tick={AX} /><YAxis yAxisId="a" tick={AX} tickFormatter={(v) => `${(v / 1e6).toFixed(0)}B`} /><YAxis yAxisId="b" orientation="right" tick={AX} />
          <Tooltip contentStyle={{ background: "#0e1729", border: "1px solid #2a3b5c" }} />
          <Bar yAxisId="b" dataKey="branches" fill="#1f4e8c" name="Branches" /><Line yAxisId="a" dataKey="deposits_k" stroke="#14b8a6" dot={false} name="Deposits ($k)" />
        </ComposedChart></ResponsiveContainer></div>
      </div>
      <div className="card p-3">
        <H t="Largest institutions (June 30 2026)" />
        <table className="tbl w-full"><thead><tr><th>Institution</th><th>Branches</th><th>Share</th></tr></thead>
          <tbody>{d.top_banks.slice(0, 10).map((b: any) => (
            <tr key={b.cert} className="cursor-pointer hover:bg-ink-800" onClick={() => ctx.setCert(b.cert)}><td>{b.bank_name}</td><td>{b.branches}</td><td>{pct(b.market_share)}</td></tr>))}</tbody></table>
        <p className="mt-1 text-[10px] text-ink-400">Shares use branch-booked deposits; headquarters booking offices inflate some institutions.</p>
      </div>
    </div>
  );
}

/* ---------------- Geo ---------------- */
export function Geo({ ctx }: { ctx: Ctx }) {
  const f = ctx.branchFilter;
  return (
    <div className="space-y-4">
      <H t="ORBIT Geo: market intelligence" />
      <div>
        <label className="label" htmlFor="layer">Map layer</label>
        <select id="layer" className="input mt-1" value={ctx.layer} onChange={(e) => { ctx.setOverrideHex(null); ctx.setLayer(e.target.value); }}>
          {Object.entries(ctx.layers).map(([k, v]: any) => <option key={k} value={k}>{v.label}</option>)}
        </select>
        {ctx.layers[ctx.layer] && <p className="mt-1 text-[11px] text-ink-400">Status: {ctx.layers[ctx.layer].status.replace(/_/g, " ")} · unit {ctx.layers[ctx.layer].unit} · aggregation {ctx.layers[ctx.layer].agg} when zoomed out</p>}
      </div>
      <fieldset className="card space-y-2 p-3">
        <legend className="label px-1">Branch filters</legend>
        <div className="grid grid-cols-2 gap-2">
          <label className="text-xs">Year<select className="input" value={f.year || ""} onChange={(e) => ctx.setBranchFilter({ ...f, year: e.target.value })}>
            <option value="">2026</option>{Array.from({ length: 14 }, (_, i) => 2025 - i).map((y) => <option key={y}>{y}</option>)}</select></label>
          <label className="text-xs">County<select className="input" value={f.county || ""} onChange={(e) => ctx.setBranchFilter({ ...f, county: e.target.value })}>
            <option value="">All</option>{COUNTIES.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
          <label className="text-xs">Service type<select className="input" value={f.service_type || ""} onChange={(e) => ctx.setBranchFilter({ ...f, service_type: e.target.value })}>
            <option value="">All</option><option value="11">11 Full service brick &amp; mortar</option><option value="12">12 Full service retail</option><option value="21">21 Limited: administrative</option><option value="23">23 Limited: drive-through</option><option value="29">29 Limited: other</option></select></label>
          <div className="grid grid-cols-2 gap-1 text-xs"><label>Min $M<input className="input" inputMode="numeric" value={f.min || ""} onChange={(e) => ctx.setBranchFilter({ ...f, min: e.target.value })} /></label>
            <label>Max $M<input className="input" inputMode="numeric" value={f.max || ""} onChange={(e) => ctx.setBranchFilter({ ...f, max: e.target.value })} /></label></div>
        </div>
        <p className="text-[11px] text-ink-400">{ctx.branches.length} branches shown. Select an institution in the header to highlight its branches.</p>
      </fieldset>
      <p className="text-xs text-ink-400">Click any hexagon for demographics, provenance, nearby branches, model explanation and eligibility. Click a branch for its deposit history and forecast.
        Zoomed out, cells are aggregated to H3 res 7 or 8 for display only; analytics run at res 9.</p>
    </div>
  );
}

/* ---------------- Cell detail ---------------- */
export function CellDetail({ h3, onClose, ctx }: { h3: string; onClose: () => void; ctx: Ctx }) {
  const { d, e } = useApi(`/h3/${h3}`, [h3]);
  return (
    <div className="card p-3 text-xs shadow-xl" role="dialog" aria-label={`Cell ${h3}`}>
      <H t={`Cell ${h3}`}><button className="btn-ghost px-2 py-0.5" onClick={onClose} aria-label="Close cell panel">✕</button></H>
      {e && <p className="text-rose-300">{e}</p>}
      {d && (<div className="space-y-2">
        <p className="text-ink-400">H3 res 9 · {d.area_km2.toFixed(3)} km² · county {d.county_fips}</p>
        <section><div className="mb-1 flex gap-1"><b className="text-ink-200">Demographics</b><Badge s="observed" /></div>
          <div className="grid grid-cols-2 gap-1"><span>Population {num(d.demographics.population)}</span><span>Households {num(d.demographics.households)}</span>
            <span>Median HH income {d.demographics.bg_median_hh_income ? `$${num(d.demographics.bg_median_hh_income)} ±${num(d.demographics.bg_median_hh_income_moe)}` : "suppressed"}</span>
            <span>Jobs {num(d.employment.jobs_in_cell)}</span></div>
          <p className="mt-1 text-[10px] text-ink-400">{d.demographics.source}. Block group {d.demographics.dominant_block_group}.</p></section>
        <section><div className="mb-1 flex gap-1"><b className="text-ink-200">Banking</b><Badge s="observed" /><Badge s="derived" /></div>
          <div className="grid grid-cols-2 gap-1"><span>Branches in cell {d.banking.branches_in_cell}</span><span>Within ~1 km {num(d.banking.branches_k3)}</span>
            <span>Nearest branch {num(d.banking.minutes_to_nearest_branch_proxy, 1)} min (proxy)</span><span>Within 10-min proxy {d.banking.branches_10min_proxy}</span></div></section>
        <section><div className="mb-1 flex gap-1"><b className="text-ink-200">Modeled demand</b><Badge s="modeled" /></div>
          <span>Deposit-potential index {money(d.modeled.demand_potential_k)} · outside-option share {pct(d.modeled.outside_share)}</span></section>
        <section><b className="text-ink-200">Eligibility</b> <span className={d.eligibility.candidate_eligible ? "text-emerald-400" : "text-amber-400"}>{d.eligibility.candidate_eligible ? "eligible" : "not eligible"}</span>
          <p className="text-[10px] text-ink-400">{d.eligibility.rule}</p></section>
        {d.site_forecast && (<section className="rounded border border-violet-500/30 p-2"><div className="mb-1 flex gap-1"><b className="text-ink-200">Generic new-branch forecast</b><Badge s="forecast" /></div>
          <div className="h-24"><ResponsiveContainer><BarChart data={[1, 2, 3, 4, 5].map((y) => ({ y: `Y${y}`, v: d.site_forecast[`y${y}_k`] / 1000 }))} margin={{ left: -20 }}>
            <XAxis dataKey="y" tick={AX} /><YAxis tick={AX} unit="M" /><Bar dataKey="v" fill="#8b5cf6" /></BarChart></ResponsiveContainer></div>
          <p>Year 3: {money(d.site_forecast.y3_k)} (80%: {money(d.site_forecast.y3_lo80_k)} to {money(d.site_forecast.y3_hi80_k)}) · model {d.site_forecast.model}</p>
          <p>Modeled standalone Huff capture {money(d.site_forecast.standalone_capture_k)} <Badge s="modeled" /></p>
          <p className="text-[10px] text-ink-400">Forecast and allocation are different methods; ORBIT reports both and never adds them.</p></section>)}
        {d.explanation && (<section><b className="text-ink-200">Why (TreeSHAP, year 3)</b>
          <ul className="mt-1 space-y-0.5">{d.explanation.top_features.map((t: any) => <li key={t.feature} className="flex justify-between"><span>{t.feature} = {t.value.toFixed(2)}</span><span className={t.shap >= 0 ? "text-emerald-400" : "text-rose-400"}>{t.shap >= 0 ? "+" : ""}{t.shap.toFixed(3)}</span></li>)}
            <li className="flex justify-between"><span>graph embedding (64 dims, total)</span><span>{d.explanation.shap_graph_embedding_total.toFixed(3)}</span></li></ul>
          <p className="text-[10px] text-ink-400">{d.explanation.method}</p></section>)}
        <div className="flex flex-wrap gap-1 pt-1">
          {d.eligibility.candidate_eligible && <button className="btn-ghost" onClick={() => { ctx.setInterventions((x: Intervention[]) => [...x, { type: "open", h3, format: "traditional" }]); ctx.setTab("twin"); }}>Propose branch here (Twin)</button>}
          <button className="btn-ghost" onClick={() => ctx.setExcluded((x: string[]) => (x.includes(h3) ? x : [...x, h3]))}>{ctx.excluded.includes(h3) ? "Excluded from optimization" : "Exclude from optimization"}</button>
        </div>
      </div>)}
    </div>
  );
}

/* ---------------- Branch detail ---------------- */
export function BranchDetail({ id, onClose, ctx }: { id: number; onClose: () => void; ctx: Ctx }) {
  const { d, e } = useApi(`/branches/${id}`, [id]);
  const chart = useMemo(() => {
    if (!d) return [];
    const h = d.history.map((r: any) => ({ year: r.year, observed: r.deposits_k / 1000 }));
    const f = (d.forecast || []).map((r: any) => ({ year: r.year, forecast: r.forecast_k / 1000, band: [r.lo80_k / 1000, r.hi80_k / 1000] }));
    return [...h, ...f];
  }, [d]);
  return (
    <div className="card p-3 text-xs shadow-xl" role="dialog" aria-label="Branch intelligence">
      <H t="Branch intelligence"><button className="btn-ghost px-2 py-0.5" onClick={onClose} aria-label="Close branch panel">✕</button></H>
      {e && <p className="text-rose-300">{e}</p>}
      {d && (<div className="space-y-2">
        <p className="text-sm text-white">{d.profile.branch_name}</p>
        <p className="text-ink-300">{d.profile.bank_name} · {d.profile.address}, {d.profile.city} {d.profile.state} · FDIC branch #{d.profile.branch_id} · service type {d.profile.service_type}{d.profile.is_main_office ? " · main office" : ""}</p>
        {d.profile.flag_booking_outlier && <p className="text-amber-300">Flag: deposits above the market 99.5th percentile (likely booking office); excluded from model training labels.</p>}
        <div className="h-44"><ResponsiveContainer><ComposedChart data={chart} margin={{ left: -15, right: 5 }}>
          <CartesianGrid stroke="#1b2944" /><XAxis dataKey="year" tick={AX} /><YAxis tick={AX} unit="M" />
          <Tooltip contentStyle={{ background: "#0e1729", border: "1px solid #2a3b5c" }} formatter={(v: any) => (Array.isArray(v) ? v.map((x) => x.toFixed(1)).join("-") : Number(v).toFixed(1)) + "M"} />
          <Area dataKey="band" fill="#8b5cf6" fillOpacity={0.2} stroke="none" name="80% interval" /><Line dataKey="observed" stroke="#38bdf8" name="Observed SOD" /><Line dataKey="forecast" stroke="#a78bfa" strokeDasharray="4 3" name="Forecast" />
          <Legend wrapperStyle={{ fontSize: 10 }} /></ComposedChart></ResponsiveContainer></div>
        <p className="text-[10px] text-ink-400">{d.history_status}; {d.forecast_status || "no forecast (zero deposits or booking-office flag)"}</p>
        {d.mob_simulated && (<details><summary className="cursor-pointer text-ink-200">Months 1-60 curve <Badge s="simulated" /></summary>
          <div className="h-28"><ResponsiveContainer><LineChart data={d.mob_simulated.points} margin={{ left: -15 }}><XAxis dataKey="month" tick={AX} /><YAxis tick={AX} tickFormatter={(v) => `${(v / 1000).toFixed(0)}M`} />
            <Line dataKey="deposits_k" stroke="#f59e0b" dot={false} /></LineChart></ResponsiveContainer></div><p className="text-[10px] text-amber-300">{d.mob_simulated.label}</p></details>)}
        {d.catchment && (<section><div className="flex items-center gap-1"><b className="text-ink-200">Modeled catchment</b><Badge s="modeled" /></div>
          <p>Modeled capture {money(d.catchment.modeled_total_k)} · fitted attractiveness {d.catchment.attractiveness.toFixed(2)}</p>
          <button className="btn-ghost mt-1" onClick={() => ctx.setOverrideHex({ hexes: d.catchment.cells.map((c: any) => ({ h3: c.h3, value: c.modeled_k })), label: `Modeled catchment of #${id} ($k by cell)` })}>Show catchment on map</button>
          <p className="text-[10px] text-ink-400">{d.catchment.label}</p></section>)}
        {d.neighbors && (<section><b className="text-ink-200">Within 5 km</b>
          <p>Own-bank branches: {d.neighbors.own_bank.length} · competitor branches: {d.neighbors.competitors.length}</p>
          <table className="tbl mt-1 w-full"><thead><tr><th>Competitor</th><th>km</th><th>Deposits</th></tr></thead>
            <tbody>{d.neighbors.competitors.slice(0, 6).map((c: any) => <tr key={c.branch_id}><td>{c.bank_name}</td><td>{c.km.toFixed(1)}</td><td>{money(c.deposits_k)}</td></tr>)}</tbody></table></section>)}
        {d.access && <p className="text-ink-400">Branches within 10-minute proxy: {d.access.branches_10min_proxy}. {d.access.label}.</p>}
        <button className="btn-ghost" onClick={() => { ctx.setTab("twin"); ctx.setBranchId(id); }}>Close / relocate / resize in Twin</button>
      </div>)}
    </div>
  );
}

/* ---------------- Candidates ---------------- */
export function Candidates({ ctx }: { ctx: Ctx }) {
  const [county, setCounty] = useState("17043");
  const [sort, setSort] = useState("y3_k");
  const [bankSpecific, setBankSpecific] = useState(false);
  const [evals, setEvals] = useState<Record<string, any>>({});
  const q = `/candidates?limit=40&sort=${sort}${county ? `&county=${county}` : ""}${bankSpecific && ctx.cert ? `&cert=${ctx.cert}` : ""}${ctx.excluded.length ? `&exclude=${ctx.excluded.join(",")}` : ""}`;
  const { d, e, l } = useApi(q, [q]);
  useEffect(() => {
    if (d) ctx.setMarkers(d.items.slice(0, 40).map((c: any) => ({ lat: c.lat, lon: c.lon, kind: "selected", label: `${c.h3}: Y3 ${money(c.y3_k)}` })));
  }, [d]);
  const evaluate = async (h: string) => {
    if (!ctx.cert) { ctx.setErr("Select an institution to compute incremental network value."); return; }
    setEvals((x) => ({ ...x, [h]: { loading: true } }));
    try { const r = await post("/candidates/evaluate", { focal_cert: ctx.cert, h3: h, format: "traditional" }); setEvals((x) => ({ ...x, [h]: r })); }
    catch (err: any) { setEvals((x) => ({ ...x, [h]: { error: err.message } })); }
  };
  return (
    <div className="space-y-3">
      <H t="Candidate site explorer" s={<><Badge s="forecast" /><Badge s="modeled" /></>} />
      <p className="text-[11px] text-ink-400">Each row is an eligible H3 res-9 cell, an analytical site and not a verified real-estate parcel. Forecasts use pre-opening information only.</p>
      <div className="grid grid-cols-2 gap-2 text-xs">
        <label>County<select className="input" value={county} onChange={(e) => setCounty(e.target.value)}><option value="">All (slow)</option>{COUNTIES.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <label>Sort by<select className="input" value={sort} onChange={(e) => setSort(e.target.value)}><option value="y3_k">Forecast year-3 deposits</option><option value="standalone_capture_k">Modeled standalone capture</option><option value="interval_log_ratio">Lowest uncertainty</option></select></label>
      </div>
      <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={bankSpecific} onChange={(e) => setBankSpecific(e.target.checked)} disabled={!ctx.cert} />Score with the selected institution's context (bank size, own-branch proximity)</label>
      {l && <p className="text-ink-400">Scoring…</p>}{e && <p className="text-rose-300">{e}</p>}
      {d && (<div className="overflow-x-auto"><table className="tbl w-full">
        <thead><tr><th>Cell</th><th>Y3 forecast (80%)</th><th>Standalone</th><th>Comp. ~1km</th><th>Net incr.</th><th></th></tr></thead>
        <tbody>{d.items.map((c: any) => (
          <tr key={c.h3} className="hover:bg-ink-800">
            <td><button className="font-mono text-[10px] text-orbit-electric underline" onClick={() => ctx.setCell(c.h3)}>{c.h3}</button></td>
            <td>{money(c.y3_k)}<div className="text-[10px] text-ink-400">{money(c.y3_lo80_k ?? c.y3_lo80_k_bank)}–{money(c.y3_hi80_k ?? c.y3_hi80_k_bank)}</div></td>
            <td>{money(c.standalone_capture_k)}</td><td>{num(c.br_k3)}</td>
            <td>{evals[c.h3]?.loading ? "…" : evals[c.h3]?.error ? "err" : evals[c.h3] ? <span title={`gross ${money(evals[c.h3].gross_k)}; same-bank ${money(evals[c.h3].same_bank_redistribution_k)}; NPV ${money(evals[c.h3].npv_k)}`}>{money(evals[c.h3].net_incremental_k)}</span> : <button className="text-orbit-electric underline" onClick={() => evaluate(c.h3)}>compute</button>}</td>
            <td className="whitespace-nowrap"><button className="text-emerald-400" title="Add to Twin scenario" onClick={() => ctx.setInterventions((x: Intervention[]) => [...x, { type: "open", h3: c.h3, format: "traditional" }])}>+ scenario</button>{" "}
              <button className="text-rose-400" title="Exclude from optimization" onClick={() => ctx.setExcluded((x: string[]) => [...x, c.h3])}>exclude</button></td>
          </tr>))}</tbody></table>
        <p className="mt-1 text-[10px] text-ink-400">{d.assumptions} Net incremental = modeled change in the selected institution's total deposits after cannibalization (Huff). {ctx.excluded.length} cells excluded.</p></div>)}
    </div>
  );
}

/* ---------------- Optimize ---------------- */
export function Optimize({ ctx }: { ctx: Ctx }) {
  const [p, setP] = useState<any>({ counties: ["17043"], budget_k: 15000, objective: "npv", formulation: "choice", horizon_years: 5, max_open: 5, max_close: 3, max_relocate: 1,
    formats: ["traditional", "small_format"], margin: 0.025, discount_rate: 0.08, closure_cost_k: 400, coverage_minutes: 10, coverage_min_share: "", min_separation_km: 1,
    n_candidates: 30, beta: "", demand_growth: 1, competitor_mult: 1, time_limit_s: 45, locked: "" });
  const [job, setJob] = useState<any>(null); const [res, setRes] = useState<any>(null); const [err, setErr] = useState<string | null>(null);
  const timer = useRef<any>(null);
  const set = (k: string, v: any) => setP((x: any) => ({ ...x, [k]: v }));
  const run = async () => {
    if (!ctx.cert) { setErr("Select an institution in the header first."); return; }
    setErr(null); setRes(null);
    const body: any = { ...p, focal_cert: ctx.cert, excluded_cells: ctx.excluded, locked_branch_ids: p.locked ? p.locked.split(/[ ,]+/).filter(Boolean).map(Number) : [],
      coverage_min_share: p.coverage_min_share === "" ? null : Number(p.coverage_min_share), beta: p.beta === "" ? null : Number(p.beta) };
    delete body.locked;
    for (const k of ["budget_k", "horizon_years", "max_open", "max_close", "max_relocate", "margin", "discount_rate", "closure_cost_k", "coverage_minutes", "min_separation_km", "n_candidates", "demand_growth", "competitor_mult", "time_limit_s"]) body[k] = Number(body[k]);
    try {
      const j = await post("/optimization/run", body); setJob({ ...j, progress: [] });
      clearInterval(timer.current);
      timer.current = setInterval(async () => {
        const s = await api(`/optimization/jobs/${j.job_id}`); setJob(s);
        if (!["queued", "running"].includes(s.status)) {
          clearInterval(timer.current);
          if (s.status !== "error") {
            const r = await api(`/optimization/jobs/${j.job_id}/results`); setRes(r);
            ctx.setMarkers((r.decisions || []).filter((d: any) => d.action !== "retain").map((d: any) => ({ lat: d.lat, lon: d.lon, kind: d.action, label: `${d.action} ${d.format}` })));
          }
        }
      }, 1000);
    } catch (e: any) { setErr(e.message); }
  };
  useEffect(() => () => clearInterval(timer.current), []);
  const exportFile = (kind: "json" | "csv") => {
    if (!res) return;
    const blob = kind === "json" ? new Blob([JSON.stringify(res, null, 2)], { type: "application/json" })
      : new Blob([["action,format,h3,lat,lon,branch_id,milp_modeled_deposits_k", ...res.decisions.map((d: any) => [d.action, d.format, d.h3, d.lat, d.lon, d.branch_id ?? "", d.milp_modeled_deposits_k ?? ""].join(","))].join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `orbit_optimization_${job?.job_id}.${kind}`; a.click();
  };
  const F = ({ k, l, step, w }: any) => <label className={`text-xs ${w || ""}`}>{l}<input className="input" type="number" step={step || "any"} value={p[k]} onChange={(e) => set(k, e.target.value)} /></label>;
  const pe = res?.post_evaluation;
  return (
    <div className="space-y-3">
      <H t="ORBIT Optimize: network MILP" s={<Badge s="modeled" />} />
      <p className="text-[11px] text-ink-400">{ctx.bank ? `${ctx.bank.bank_name}: ${ctx.bank.branches} branches in market.` : "Select an institution."} Solved with HiGHS on res-7 (choice) or res-8 (capacitated) demand points, then re-evaluated on the res-9 simulator.</p>
      <fieldset className="card grid grid-cols-2 gap-2 p-3">
        <legend className="label px-1">Scope and objective</legend>
        <label className="col-span-2 text-xs">Counties (max 4)<select multiple className="input h-20" value={p.counties} onChange={(e) => set("counties", Array.from(e.target.selectedOptions).map((o) => o.value).slice(0, 4))}>
          {COUNTIES.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <label className="text-xs">Objective<select className="input" value={p.objective} onChange={(e) => set("objective", e.target.value)}><option value="npv">Max incremental NPV</option><option value="deposits">Max modeled deposits</option><option value="coverage">Max coverage</option><option value="cost">Min cost</option></select></label>
        <label className="text-xs">Formulation<select className="input" value={p.formulation} onChange={(e) => set("formulation", e.target.value)}><option value="choice">Exact choice linearization</option><option value="capacitated">Capacitated allocation</option></select></label>
        <F k="budget_k" l="Capital budget ($k)" /><F k="horizon_years" l="Horizon (years)" /><F k="max_open" l="Max openings" /><F k="max_close" l="Max closures" /><F k="max_relocate" l="Max relocations" /><F k="n_candidates" l="Candidate sites screened" />
      </fieldset>
      <fieldset className="card grid grid-cols-2 gap-2 p-3">
        <legend className="label px-1">Assumptions and constraints</legend>
        <label className="col-span-2 text-xs">Formats<select multiple className="input h-16" value={p.formats} onChange={(e) => set("formats", Array.from(e.target.selectedOptions).map((o) => o.value))}>{FORMATS.map((f) => <option key={f}>{f}</option>)}</select></label>
        <F k="margin" l="Net deposit margin" step="0.001" /><F k="discount_rate" l="Discount rate" step="0.01" /><F k="closure_cost_k" l="Closure cost ($k)" /><F k="coverage_minutes" l="Coverage threshold (min, proxy)" />
        <F k="coverage_min_share" l="Min pop. coverage (blank = baseline)" step="0.01" /><F k="min_separation_km" l="Min separation (km)" step="0.1" /><F k="beta" l="Distance decay β (blank = calibrated)" step="0.01" />
        <F k="demand_growth" l="Demand growth multiplier" step="0.01" /><F k="competitor_mult" l="Competitor attractiveness ×" step="0.05" /><F k="time_limit_s" l="Time limit (s, ≤90)" />
        <label className="col-span-2 text-xs">Locked branch IDs (never close)<input className="input" value={p.locked} onChange={(e) => set("locked", e.target.value)} placeholder="e.g. 12345, 67890" /></label>
      </fieldset>
      <button className="btn-primary w-full justify-center" onClick={run} disabled={job && ["queued", "running"].includes(job.status)}>Run Optimization</button>
      {err && <p className="text-rose-300">{err}</p>}
      {job && (<div className="card p-2 text-xs" aria-live="polite"><b>Job {job.job_id}</b>: <span className={job.status.startsWith("completed") ? "text-emerald-400" : job.status === "infeasible" || job.status === "error" ? "text-rose-400" : "text-amber-300"}>{job.status}</span>
        {" "}· {num(job.elapsed_s, 1)} s of {job.time_limit_s} s limit{job.progress?.map((m: any, i: number) => <div key={i} className="text-ink-400">{m.t}s {m.message}</div>)}{job.error && <div className="text-rose-300">{job.error}</div>}</div>)}
      {res && (<div className="space-y-2 text-xs">
        <div className="card p-2"><b>Solver</b>: {res.solver.status} · result <b>{res.result_class}</b> · gap {res.solver.mip_gap !== null ? pct(res.solver.mip_gap, 2) : "n/a"} · {res.solver.seconds}s · {num(res.solver.n_vars)} vars / {num(res.solver.n_rows)} rows / {res.solver.n_int} integers
          {res.linearization_check && <div className="text-ink-400">Linearization check: max |t − direct| = {res.linearization_check.max_abs_t_error.toExponential(1)}</div>}
          {res.diagnostics && <div className="text-rose-300">{(res.diagnostics.messages || [res.diagnostics.message]).join(" ")}</div>}
          {res.binding_constraints && <div>Binding: {res.binding_constraints.join(", ") || "none"}</div>}</div>
        {res.summary && (<div className="grid grid-cols-3 gap-2"><Stat l="Open" v={res.summary.opened} /><Stat l="Close" v={res.summary.closed} /><Stat l="Relocate" v={res.summary.relocated} />
          <Stat l="Capex" v={money(res.summary.capex_k)} s={<Badge s="assumption" />} /><Stat l="Coverage after" v={pct(res.summary.coverage_share_after)} /><Stat l="Coverage req." v={pct(res.coverage_requirement)} /></div>)}
        {pe && (<div className="card p-2"><div className="mb-1 flex gap-1"><b>Baseline vs proposed (res-9 re-simulation)</b><Badge s="modeled" /></div>
          <table className="tbl w-full"><tbody>
            <tr><td>Baseline modeled deposits</td><td>{money(pe.baseline_focal_deposits_k)}</td></tr><tr><td>Proposed modeled deposits</td><td>{money(pe.proposed_focal_deposits_k)}</td></tr>
            <tr><td>Gross new-site deposits</td><td>{money(pe.gross_new_site_deposits_k)}</td></tr><tr><td>Same-bank redistribution (cannibalization)</td><td className="text-rose-300">{money(pe.same_bank_redistribution_k)}</td></tr>
            <tr><td>From competitors / outside option</td><td>{money(pe.captured_from_competitors_k)} / {money(pe.captured_from_outside_option_k)}</td></tr>
            <tr><td><b>Net incremental network deposits</b></td><td><b className={pe.net_incremental_network_deposits_k >= 0 ? "text-emerald-400" : "text-rose-400"}>{money(pe.net_incremental_network_deposits_k)}</b></td></tr>
            <tr><td>Incremental NPV <Badge s="assumption" /></td><td>{money(pe.incremental_npv_k)}</td></tr></tbody></table>
          <p className="text-[10px] text-ink-400">{pe.label}. {pe.npv_label}.</p></div>)}
        {res.decisions && (<table className="tbl w-full"><thead><tr><th>Action</th><th>Format</th><th>Site</th><th>MILP deposits</th></tr></thead>
          <tbody>{res.decisions.filter((d: any) => d.action !== "retain").map((d: any, i: number) => <tr key={i}><td>{d.action.replace("_", " ")}</td><td>{d.format}</td>
            <td className="font-mono text-[10px]">{d.branch_id ? `#${d.branch_id}` : d.h3}</td><td>{money(d.milp_modeled_deposits_k)}</td></tr>)}</tbody></table>)}
        <div className="flex gap-2"><button className="btn-ghost" onClick={() => exportFile("csv")}>Export CSV</button><button className="btn-ghost" onClick={() => exportFile("json")}>Export JSON</button></div>
        <p className="text-[10px] text-ink-400">{res.assumptions?.note} Sites are H3 analytical locations, not verified parcels. Recommendations require business review.</p>
      </div>)}
    </div>
  );
}

/* ---------------- Twin ---------------- */
export function Twin({ ctx, selectedBranch }: { ctx: Ctx; selectedBranch: number | null }) {
  const [name, setName] = useState("Scenario A");
  const [sens, setSens] = useState<any>({ demand_growth: 1, competitor_mult: 1, margin: 0.025, discount_rate: 0.08, horizon_years: 5, cost_mult: 1, mc_draws: 12, seed: 7 });
  const [list, setList] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [cmp, setCmp] = useState<string[]>([]);
  const [cmpData, setCmpData] = useState<any[]>([]);
  const refresh = () => api("/scenarios").then(setList).catch(() => {});
  useEffect(() => { refresh(); }, []);
  const ivs = ctx.interventions;
  const br = ctx.branches.find((b) => b.branch_id === selectedBranch);
  const save = async (simulate: boolean) => {
    if (!ctx.cert) { ctx.setErr("Select an institution first."); return; }
    setBusy(true);
    try {
      const s = await post("/scenarios", { name, focal_cert: ctx.cert, interventions: ivs.map(({ label, ...x }) => x), sensitivities: Object.fromEntries(Object.entries(sens).map(([k, v]) => [k, Number(v)])) });
      if (simulate) { const r = await post(`/scenarios/${s.id}/simulate`, {}); setResult({ ...r.result, id: s.id, name }); }
      refresh();
    } catch (e: any) { ctx.setErr(e.message); }
    setBusy(false);
  };
  const load = async (id: string) => {
    const s = await api(`/scenarios/${id}`); ctx.setCert(s.spec.focal_cert); ctx.setInterventions(s.spec.interventions); setSens(s.spec.sensitivities); setName(s.name);
    if (s.result) setResult({ ...s.result, id, name: s.name });
  };
  useEffect(() => { Promise.all(cmp.map((id) => api(`/scenarios/${id}`))).then(setCmpData).catch(() => {}); }, [cmp]);
  const a = result?.allocation; const ec = result?.economics;
  return (
    <div className="space-y-3 text-xs">
      <H t="ORBIT Twin: scenario simulation" s={<><Badge s="modeled" /><Badge s="simulated" /></>} />
      <p className="text-[11px] text-ink-400">Click the map to propose a branch in a cell. Click a branch to close, relocate or resize it. {ctx.bank ? `Focal institution: ${ctx.bank.bank_name}.` : "Select an institution."}</p>
      {br && (<div className="card p-2"><b>{br.bank_name}</b> #{br.branch_id} · {money(br.deposits_k)}
        <div className="mt-1 flex flex-wrap gap-1">
          <button className="btn-ghost" onClick={() => ctx.setInterventions((x: Intervention[]) => [...x, { type: "close", branch_id: br.branch_id }])} disabled={br.cert !== ctx.cert}>Close</button>
          <button className="btn-ghost" onClick={() => ctx.setInterventions((x: Intervention[]) => [...x, { type: "relocate", branch_id: br.branch_id, format: "traditional" }])} disabled={br.cert !== ctx.cert}>Relocate (then click target cell)</button>
          <button className="btn-ghost" onClick={() => ctx.setInterventions((x: Intervention[]) => [...x, { type: "resize", branch_id: br.branch_id, format: "small_format" }])} disabled={br.cert !== ctx.cert}>Resize to small format</button>
        </div>{br.cert !== ctx.cert && <p className="mt-1 text-amber-300">This branch belongs to another institution; only the focal institution's branches can be changed.</p>}</div>)}
      <div className="card p-2"><div className="mb-1 flex items-center justify-between"><b>Interventions ({ivs.length})</b><button className="text-orbit-electric underline" onClick={() => ctx.setInterventions([])}>clear</button></div>
        {ivs.length === 0 && <p className="text-ink-400">None yet.</p>}
        <ul className="space-y-1">{ivs.map((iv, i) => (<li key={i} className="flex items-center gap-1">
          <span className="w-24 font-medium">{iv.type.replace("_", " ")}</span><span className="flex-1 truncate font-mono text-[10px]">{iv.h3 || (iv.branch_id ? `#${iv.branch_id}` : "")}{iv.to_h3 ? ` → ${iv.to_h3}` : iv.type === "relocate" ? " → click map" : ""}</span>
          {(iv.type === "open" || iv.type === "relocate" || iv.type === "resize") && <select className="input w-28" value={iv.format} onChange={(e) => ctx.setInterventions((x: Intervention[]) => x.map((y, j) => (j === i ? { ...y, format: e.target.value } : y)))}>{FORMATS.map((f) => <option key={f}>{f}</option>)}</select>}
          {iv.type === "open" && <button className="text-pink-300" title="Convert to competitor entry" onClick={() => ctx.setInterventions((x: Intervention[]) => x.map((y, j) => (j === i ? { ...y, type: "competitor_entry" } : y)))}>as competitor</button>}
          <button aria-label="remove" className="text-rose-400" onClick={() => ctx.setInterventions((x: Intervention[]) => x.filter((_, j) => j !== i))}>✕</button></li>))}</ul></div>
      <fieldset className="card grid grid-cols-2 gap-2 p-2"><legend className="label px-1">Sensitivities</legend>
        {[["demand_growth", "Demand growth ×", 0.01], ["competitor_mult", "Competitor attract. ×", 0.05], ["margin", "Net deposit margin", 0.001], ["discount_rate", "Discount rate", 0.01], ["horizon_years", "Horizon (yrs)", 1], ["cost_mult", "Cost multiplier", 0.05], ["mc_draws", "Monte Carlo draws (≤24)", 1], ["seed", "Seed", 1]].map(([k, l, st]: any) =>
          <label key={k}>{l}<input className="input" type="number" step={st} value={sens[k]} onChange={(e) => setSens((s: any) => ({ ...s, [k]: e.target.value }))} /></label>)}
      </fieldset>
      <div className="flex gap-2"><input className="input" value={name} onChange={(e) => setName(e.target.value)} aria-label="Scenario name" />
        <button className="btn-primary whitespace-nowrap" disabled={busy} onClick={() => save(true)}>{busy ? "Simulating…" : "Save & simulate"}</button></div>
      {result && a && (<div className="card space-y-1 p-2"><div className="flex gap-1"><b>{result.name}</b><Badge s="modeled" /></div>
        <div className="grid grid-cols-2 gap-1">
          <Stat l="Gross proposed-site deposits" v={money(a.gross_new_site_deposits_k)} /><Stat l="Same-bank redistribution" v={<span className="text-rose-300">{money(a.same_bank_redistribution_k)}</span>} />
          <Stat l="From competitors" v={money(a.captured_from_competitors_k)} /><Stat l="From outside option" v={money(a.captured_from_outside_option_k)} />
          <Stat l="Net incremental deposits" v={<span className={a.net_incremental_network_deposits_k >= 0 ? "text-emerald-400" : "text-rose-400"}>{money(a.net_incremental_network_deposits_k)}</span>} />
          <Stat l="Incremental NPV" v={money(ec.incremental_npv_k)} s={<Badge s="assumption" />} />
          <Stat l="Pop. within 10 min of bank" v={`${pct(result.access_before.focal_pop_share_within)} → ${pct(result.access_after.focal_pop_share_within)}`} s={<Badge s="derived" />} />
          <Stat l="Demand conservation error" v={a.demand_conservation_max_abs_err.toExponential(1)} />
        </div>
        {result.monte_carlo && <p>Monte Carlo ({result.monte_carlo.draws} draws, seed {result.monte_carlo.seed}): net incremental P10 {money(result.monte_carlo.net_incremental_deposits_k.p10)} · P50 {money(result.monte_carlo.net_incremental_deposits_k.p50)} · P90 {money(result.monte_carlo.net_incremental_deposits_k.p90)}; NPV P10/P50/P90 {money(result.monte_carlo.incremental_npv_k.p10)} / {money(result.monte_carlo.incremental_npv_k.p50)} / {money(result.monte_carlo.incremental_npv_k.p90)}. <span className="text-amber-300">{result.monte_carlo.label}.</span></p>}
        {result.focal_branch_changes?.length > 0 && (<details><summary className="cursor-pointer">Most affected own branches</summary><table className="tbl w-full"><tbody>
          {result.focal_branch_changes.slice(0, 8).map((c: any) => <tr key={c.branch_id}><td>#{c.branch_id}{c.closed ? " (closed)" : ""}</td><td>{money(c.before_k)} → {money(c.after_k)}</td><td className={c.change_k < 0 ? "text-rose-300" : "text-emerald-300"}>{money(c.change_k)}</td></tr>)}</tbody></table></details>)}
        <p className="text-[10px] text-ink-400">{a.label}. No causal impact is implied.</p></div>)}
      <div className="card p-2"><div className="mb-1 flex items-center justify-between"><b>Saved scenarios (demo workspace)</b>
        <button className="text-rose-300 underline" onClick={async () => { await post("/scenarios/reset", {}); setCmp([]); refresh(); }}>reset workspace</button></div>
        <table className="tbl w-full"><tbody>{list.map((s) => (<tr key={s.id}>
          <td><input type="checkbox" aria-label={`compare ${s.name}`} checked={cmp.includes(s.id)} onChange={(e) => setCmp((c) => (e.target.checked ? [...c, s.id].slice(-3) : c.filter((x) => x !== s.id)))} /></td>
          <td>{s.name} <span className="text-ink-400">v{s.version}</span></td><td>{s.spec.interventions.length} changes</td>
          <td className="whitespace-nowrap"><button className="text-orbit-electric underline" onClick={() => load(s.id)}>load</button>{" "}
            <button className="underline" onClick={async () => { await post(`/scenarios/${s.id}/duplicate`, {}); refresh(); }}>dup</button>{" "}
            <button className="text-rose-300 underline" onClick={async () => { await api(`/scenarios/${s.id}`, { method: "DELETE" }); refresh(); }}>del</button></td></tr>))}</tbody></table>
        {list.length === 0 && <p className="text-ink-400">No saved scenarios.</p>}</div>
      {cmpData.length >= 2 && (<div className="card overflow-x-auto p-2"><b>Side-by-side comparison</b>
        <table className="tbl mt-1 w-full"><thead><tr><th>Metric</th>{cmpData.map((s) => <th key={s.id}>{s.name}</th>)}</tr></thead><tbody>
          {[["Interventions", (s: any) => s.spec.interventions.length], ["Proposed deposits", (s: any) => money(s.result?.allocation.proposed_focal_deposits_k)], ["Gross new sites", (s: any) => money(s.result?.allocation.gross_new_site_deposits_k)],
            ["Cannibalization", (s: any) => money(s.result?.allocation.same_bank_redistribution_k)], ["From competitors", (s: any) => money(s.result?.allocation.captured_from_competitors_k)],
            ["Net incremental", (s: any) => money(s.result?.allocation.net_incremental_network_deposits_k)], ["Capex", (s: any) => money(s.result?.economics.capex_k)],
            ["Incremental NPV", (s: any) => money(s.result?.economics.incremental_npv_k)], ["Coverage (10 min)", (s: any) => pct(s.result?.access_after.focal_pop_share_within)],
            ["NPV P10 / P90", (s: any) => s.result?.monte_carlo ? `${money(s.result.monte_carlo.incremental_npv_k.p10)} / ${money(s.result.monte_carlo.incremental_npv_k.p90)}` : "n/a"]].map(([l, f]: any) =>
            <tr key={l}><td>{l}</td>{cmpData.map((s) => <td key={s.id}>{s.result ? f(s) : "not simulated"}</td>)}</tr>)}</tbody></table></div>)}
    </div>
  );
}

/* ---------------- Monitor ---------------- */
export function Monitor() {
  const { d: m } = useApi("/models/metrics");
  const { d: cards } = useApi("/models");
  const { d: src } = useApi("/data/sources");
  if (!m || !cards || !src) return <p className="text-ink-400">Loading model and data inventory…</p>;
  const ex = m.baselines.existing_branch; const nw = m.baselines.new_branch;
  const rows: any[] = Object.entries(ex).filter(([k]) => !k.startsWith("_")).map(([k, v]: any) => ({ name: k, ...v }));
  for (const g of ["gnn_sage", "gnn_hetero"]) if (m[g]) rows.push({ name: g, ...m[g].existing_branch });
  const nrows: any[] = Object.entries(nw).filter(([k]) => !k.startsWith("_")).map(([k, v]: any) => ({ name: k, ...v }));
  for (const g of ["gnn_sage", "gnn_hetero"]) if (m[g]) nrows.push({ name: g, ...m[g].new_branch });
  const hz = [1, 2, 3, 4, 5].map((h) => Object.fromEntries([["h", `h${h}`], ...rows.filter((r) => r.test_oot?.by_horizon?.[h]).map((r) => [r.name, r.test_oot.by_horizon[h].wape])]));
  const pre = cards.cards.find((c: any) => c.id === "pretrain_encoder"); const het = cards.cards.find((c: any) => c.id === "gnn_hetero"); const huff = cards.cards.find((c: any) => c.id === "huff");
  const f3 = (v: any) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(3));
  const colors = ["#38bdf8", "#94a3b8", "#14b8a6", "#22c55e", "#f59e0b", "#a78bfa", "#f472b6", "#ef4444"];
  return (
    <div className="space-y-3 text-xs">
      <H t="ORBIT Monitor: validation and governance" />
      <div className="card p-2"><b>Existing-branch forecasts</b> (test: origin 2021 → 2022-2026; {m.baselines.split_sizes.existing.test_oot} out-of-time, {m.baselines.split_sizes.existing.test_spatial} spatial-holdout rows)
        <div className="overflow-x-auto"><table className="tbl mt-1 w-full"><thead><tr><th>Model</th><th>WAPE OOT</th><th>WAPE OOT, realized mkt</th><th>WAPE spatial</th><th>R² log</th><th>80% cov.</th><th>Bias</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.name}><td>{r.name}</td><td>{f3(r.test_oot?.overall.wape)}</td><td>{f3(r.test_oot_oracle_market?.overall.wape)}</td><td>{f3(r.test_spatial?.overall.wape)}</td>
            <td>{f3(r.test_oot?.overall.r2_log)}</td><td>{pct(r.test_oot?.overall.coverage_80, 0)}</td><td>{pct(r.test_oot?.overall.bias_pct, 1)}</td></tr>)}</tbody></table></div>
        <p className="mt-1 text-[10px] text-ink-400">Production scorer chosen on 2021 validation only: {ex._selected_by_validation}. On this test window, naive persistence has the lowest dollar-weighted WAPE; ORBIT reports that rather than hiding it.</p></div>
      <div className="card p-2"><b>WAPE by horizon (out-of-time)</b><div className="h-40"><ResponsiveContainer><LineChart data={hz} margin={{ left: -20 }}><CartesianGrid stroke="#1b2944" /><XAxis dataKey="h" tick={AX} /><YAxis tick={AX} />
        <Tooltip contentStyle={{ background: "#0e1729", border: "1px solid #2a3b5c" }} />{rows.map((r, i) => <Line key={r.name} dataKey={r.name} stroke={colors[i % colors.length]} dot={false} />)}<Legend wrapperStyle={{ fontSize: 9 }} /></LineChart></ResponsiveContainer></div></div>
      <div className="card p-2"><b>New-branch (de novo) forecasts</b>: {m.baselines.split_sizes.new.train} training rows; test cohorts 2022-2026, {m.baselines.split_sizes.new.test_cohorts_2022plus} rows. Sparse cohort: treat with caution.
        <table className="tbl mt-1 w-full"><thead><tr><th>Model</th><th>WAPE</th><th>R² log</th><th>80% cov.</th></tr></thead><tbody>{nrows.map((r) => <tr key={r.name}><td>{r.name}</td><td>{f3(r.test_cohorts_2022plus?.overall.wape)}</td><td>{f3(r.test_cohorts_2022plus?.overall.r2_log)}</td><td>{pct(r.test_cohorts_2022plus?.overall.coverage_80, 0)}</td></tr>)}</tbody></table></div>
      <div className="card p-2"><b>XGBoost ablations (existing, realized market)</b><ul>{Object.entries(ex._ablation_xgboost).map(([k, v]: any) => <li key={k}>{k}: WAPE {f3(Object.values(v)[0] && (Object.values(v)[0] as any).wape)}</li>)}</ul>
        <b className="mt-1 block">Top TreeSHAP features (existing)</b><ul>{ex._shap_xgboost_top20.slice(0, 8).map((s: any) => <li key={s.feature}>{s.feature}: {s.mean_abs_shap_log}</li>)}</ul></div>
      <div className="card p-2"><b>Graph and embeddings</b>
        <p>Pretraining graph: {num(pre.graph.cells)} cells; edges {Object.entries(pre.graph.edges).map(([k, v]: any) => `${k} ${num(v)}`).join(", ")}. Held-out commute link AUC {f3(pre.metrics.heldout_commute_link_auc)}.</p>
        {het?.graph_2021 && <p>HeteroGNN 2021 snapshot: {num(het.graph_2021.cells)} cells, {num(het.graph_2021.branches)} branches, {het.graph_2021.banks} banks; edges {Object.entries(het.graph_2021.edges).map(([k, v]: any) => `${k} ${num(v)}`).join(", ")}.</p>}
        {het?.relation_gates && <p className="text-ink-400">Mean learned relation gates (layer 2, cells): {JSON.stringify(het.relation_gates.layer2_cell)}. Gate weights are not causal importance.</p>}</div>
      <div className="card p-2"><b>Demand allocation (Huff)</b><p>β {huff.beta_per_min_assumed}/min (assumed) · outside share {pct(huff.outside_share_assumed, 0)} (assumed) · fit WAPE {f3(huff.fit_wape_vs_capped_obs)} (in-sample, attractiveness fitted).
        Out-of-time 2021→2026 network-change backtest: Spearman {f3(huff.backtest_2021_to_2026.spearman_modeled_vs_observed_change_all)} on {huff.backtest_2021_to_2026.surviving_branches} surviving branches. The modeled redistribution does not yet predict observed branch changes, so cannibalization estimates are hypotheses.</p></div>
      <div className="card p-2"><b>Sources, vintages and freshness</b><table className="tbl w-full"><tbody>{src.sources.map((s: any) => <tr key={s.id}><td className="font-medium">{s.name}</td><td>{s.vintage}</td><td>{s.retrieved ? s.retrieved.slice(0, 10) : "not ingested"}</td></tr>)}</tbody></table>
        <details className="mt-1"><summary className="cursor-pointer">Limitations</summary><ul className="list-disc pl-4">{src.sources.map((s: any) => <li key={s.id}>{s.limitations}</li>)}</ul></details>
        <details className="mt-1"><summary className="cursor-pointer">Quality report</summary><pre className="whitespace-pre-wrap text-[10px]">{JSON.stringify(src.quality_report, null, 1)}</pre></details></div>
    </div>
  );
}

/* ---------------- Copilot ---------------- */
export function Copilot({ ctx }: { ctx: Ctx }) {
  const [msgs, setMsgs] = useState<{ q: string; a?: string; tools?: string[] }[]>([]);
  const [q, setQ] = useState(""); const [busy, setBusy] = useState(false);
  const ask = async (text: string) => {
    if (!text.trim()) return;
    setMsgs((m) => [...m, { q: text }]); setQ(""); setBusy(true);
    try { const r = await post("/assistant/query", { question: text, context: { cert: ctx.cert } }); setMsgs((m) => m.map((x, i) => (i === m.length - 1 ? { ...x, a: r.answer, tools: r.tools } : x))); }
    catch (e: any) { setMsgs((m) => m.map((x, i) => (i === m.length - 1 ? { ...x, a: `Error: ${e.message}` } : x))); }
    setBusy(false);
  };
  const ex = [`Where should ${ctx.bank?.bank_name?.split(",")[0] || "the bank"} open five branches within a $15M budget?`, "Which constraints bound the solution?", "How does a 20% budget reduction affect the optimized network?",
    "Which branches are potentially cannibalized by this scenario?", "Explain why 892664cdbdbffff is promising and how confident the forecast is", "How accurate are the models?"];
  return (
    <div className="flex h-full flex-col text-xs">
      <H t="ORBIT Copilot" />
      <p className="mb-2 rounded border border-ink-700 p-2 text-[11px] text-ink-300">Deterministic, data-grounded assistant. No large language model is connected in this deployment. It calls a fixed set of read-only ORBIT tools and never runs arbitrary queries or saves changes.</p>
      <div className="flex flex-wrap gap-1">{ex.map((e) => <button key={e} className="rounded border border-ink-600 px-2 py-0.5 text-left text-[11px] hover:bg-ink-800" onClick={() => ask(e)}>{e}</button>)}</div>
      <div className="mt-2 flex-1 space-y-2 overflow-y-auto" aria-live="polite">
        {msgs.map((m, i) => (<div key={i}><div className="ml-8 rounded-lg bg-ink-700 p-2 text-white">{m.q}</div>
          <div className="mr-8 mt-1 rounded-lg border border-ink-700 p-2">{m.a ?? "…"}{m.tools?.length ? <div className="mt-1 text-[10px] text-ink-400">tools: {m.tools.join(", ")}</div> : null}</div></div>))}
      </div>
      <form className="mt-2 flex gap-2" onSubmit={(e) => { e.preventDefault(); ask(q); }}><input className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask about a cell, branch, scenario or optimization" aria-label="Question" />
        <button className="btn-primary" disabled={busy}>Ask</button></form>
    </div>
  );
}
