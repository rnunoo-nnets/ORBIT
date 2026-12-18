import Link from "next/link";
import { Wordmark, Logo } from "@/components/Logo";

const MODULES = [
  { name: "ORBIT Geo", body: "H3 resolution-9 market intelligence: population, income, employment, business activity, branch density, observed deposits and modeled demand on one map." },
  { name: "ORBIT Predict", body: "Graph-neural H3 embeddings and benchmarked forecasters for 1-5 year branch deposits and candidate-site potential, with calibrated intervals and SHAP explanations." },
  { name: "ORBIT Optimize", body: "Mixed-integer network optimization (HiGHS) for openings, closures, relocations and formats under budget, coverage, separation and capacity constraints." },
  { name: "ORBIT Twin", body: "A versioned digital twin of the branch network. Propose openings, closures, relocations or competitor entry and re-run the demand allocation." },
  { name: "ORBIT Monitor", body: "Holdout metrics by method, horizon and geography; interval coverage; ablations; data vintages and freshness; graph inventory." },
  { name: "ORBIT Copilot", body: "Ask questions in plain language. Answers are grounded in ORBIT's data, forecasts, solver results and scenarios, with the tools used listed." },
];

const USES = [
  ["Expansion under a fixed budget", "Rank H3 sites, then let the MILP choose the set of openings that maximizes modeled network value, not independent site scores."],
  ["Consolidation without losing access", "Close overlapping branches while holding population within a drive-time proxy at or above today's level."],
  ["Format strategy", "Compare traditional, small-format, community, advisory and digital-assisted formats as explicit, editable assumptions."],
  ["Competitive response", "Simulate a competitor opening nearby and see which of your branches the model expects to lose deposits."],
  ["Market entry screening", "Find areas with high modeled demand potential and low branch access."],
  ["Board-ready scenario comparison", "Save, duplicate and compare scenarios side by side with downside / median / upside ranges."],
];

export default function Home() {
  return (
    <main className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-ink-800 bg-ink-950/85 backdrop-blur">
        <nav className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3" aria-label="Main">
          <Wordmark />
          <div className="flex items-center gap-5 text-sm text-ink-300">
            <a href="#modules" className="hidden hover:text-white sm:inline">Modules</a>
            <a href="#use-cases" className="hidden hover:text-white sm:inline">Use cases</a>
            <Link href="/methodology" className="hover:text-white">Methodology</Link>
            <Link href="/app" className="btn-primary">Launch Demo</Link>
          </div>
        </nav>
      </header>

      <section className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 opacity-40" aria-hidden="true"
             style={{ background: "radial-gradient(60% 60% at 70% 20%, rgba(79,140,255,.25), transparent 60%), radial-gradient(40% 50% at 20% 80%, rgba(20,184,166,.18), transparent 60%)" }} />
        <div className="relative mx-auto grid max-w-6xl gap-10 px-5 py-20 md:grid-cols-[1.2fr_1fr] md:py-28">
          <div>
            <p className="label mb-4 text-orbit-teal">Operational &amp; Real-Time Branch Intelligence Twin</p>
            <h1 className="text-4xl font-semibold leading-tight tracking-tight text-white md:text-5xl">Intelligence for every location.<br />Strategy for every network.</h1>
            <p className="mt-5 max-w-xl text-ink-300">
              ORBIT combines FDIC branch deposits, Census and LEHD data on a hexagonal H3 grid with graph neural networks, spatial interaction modeling
              and mixed-integer optimization to help financial institutions decide where to open, close, relocate or reformat branches.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/app" className="btn-primary px-5 py-2.5 text-base">Launch Demo</Link>
              <Link href="/methodology" className="btn-ghost px-5 py-2.5 text-base">Read the methodology</Link>
            </div>
            <p className="mt-6 max-w-xl rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 text-xs text-amber-200">
              Research prototype. ORBIT is an independent NNETS LLC product built only on public data. It is not affiliated with or endorsed by any bank.
              The live demo covers the Chicago metro (13 Illinois and Indiana counties). Forecasts and simulations are decision support, not approved investments.
            </p>
          </div>
          <div className="card relative p-5" aria-label="Demo coverage facts">
            <div className="flex items-center gap-2"><Logo size={22} /><span className="label">Chicago vertical slice</span></div>
            <dl className="mt-4 grid grid-cols-2 gap-4 text-sm">
              {[["122,049", "H3 res-9 land cells"], ["2,135", "FDIC branches, June 30 2026"], ["2012-2026", "SOD years ingested"], ["9.37M", "residents (ACS 2020-24)"],
                ["13", "IL / IN counties"], ["HiGHS", "MILP solver"]].map(([v, l]) => (
                <div key={l}><dt className="text-2xl font-semibold text-white">{v}</dt><dd className="text-xs text-ink-400">{l}</dd></div>
              ))}
            </dl>
            <p className="mt-4 text-[11px] text-ink-400">Annual FDIC data are observations as of June 30; ORBIT does not claim real-time deposit data.</p>
          </div>
        </div>
      </section>

      <section id="modules" className="mx-auto max-w-6xl px-5 py-16">
        <h2 className="text-2xl font-semibold text-white">Six connected modules</h2>
        <div className="mt-8 grid gap-4 md:grid-cols-3">
          {MODULES.map((m) => (
            <article key={m.name} className="card p-5">
              <h3 className="font-semibold text-white">{m.name}</h3>
              <p className="mt-2 text-sm text-ink-300">{m.body}</p>
            </article>
          ))}
        </div>
      </section>

      <section id="use-cases" className="border-y border-ink-800 bg-ink-900/40">
        <div className="mx-auto max-w-6xl px-5 py-16">
          <h2 className="text-2xl font-semibold text-white">Built for distribution decisions</h2>
          <p className="mt-2 max-w-2xl text-sm text-ink-300">For regional banks, community banks, national banks and banking consultants that need network analytics without building an in-house geospatial team.
            Credit-union coverage requires NCUA data and is a planned, separately validated extension.</p>
          <div className="mt-8 grid gap-4 md:grid-cols-2">
            {USES.map(([t, b]) => (
              <div key={t} className="flex gap-3"><span className="mt-1.5 h-2 w-2 flex-none rounded-full bg-orbit-teal" aria-hidden="true" />
                <div><h3 className="font-medium text-white">{t}</h3><p className="text-sm text-ink-300">{b}</p></div></div>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-5 py-16">
        <h2 className="text-2xl font-semibold text-white">Public data, transparent methods</h2>
        <div className="mt-6 grid gap-4 text-sm text-ink-300 md:grid-cols-3">
          <div className="card p-5"><h3 className="font-semibold text-white">Data</h3><p className="mt-2">FDIC Summary of Deposits 2012-2026, ACS 2020-2024 5-year block groups, LEHD LODES8 2012-2024 (jobs, residents, commuting flows) and Census boundaries,
            all mapped to H3 resolution 9 with provenance and quality flags.</p></div>
          <div className="card p-5"><h3 className="font-semibold text-white">Models</h3><p className="mt-2">Self-supervised heterogeneous GNN embeddings (commute, adjacency, similarity relations), GraphSAGE and gated hetero-GNN forecasters,
            benchmarked against persistence, GLM and XGBoost on out-of-time and spatially held-out data. Results, including where simple baselines win, are published in Monitor.</p></div>
          <div className="card p-5"><h3 className="font-semibold text-white">Decisions</h3><p className="mt-2">A calibrated Huff-style demand allocation conserves modeled demand, and an exact mixed-integer linearization of the choice model selects network changes.
            Every solution is re-checked on the full-resolution simulator.</p></div>
        </div>
        <p className="mt-6 text-xs text-ink-400">Research foundations include KnowSite (Liu et al., 2023), Region2Vec (Luo et al., 2022), HUGAT (Kim &amp; Yoon, 2025), Hopmans (1986) and Zhang &amp; Rushton (2008).
          ORBIT is an original implementation; those papers' results are not claimed to reproduce here.</p>
      </section>

      <footer className="border-t border-ink-800">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-5 py-8 text-xs text-ink-400 md:flex-row md:justify-between">
          <span>© 2026 NNETS LLC. ORBIT is a research and decision-support prototype.</span>
          <span>Demo inquiries: a contact workflow is not yet configured for this prototype.</span>
        </div>
      </footer>
    </main>
  );
}
