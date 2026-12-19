import Link from "next/link";
import { Wordmark } from "@/components/Logo";

const S = ({ id, t, children }: { id: string; t: string; children: React.ReactNode }) => (
  <section id={id} className="scroll-mt-20 border-t border-ink-800 py-8"><h2 className="text-xl font-semibold text-white">{t}</h2><div className="prose-sm mt-3 space-y-3 text-sm text-ink-300">{children}</div></section>
);
const M = ({ children }: { children: React.ReactNode }) => <pre className="overflow-x-auto rounded-lg border border-ink-700 bg-ink-900 p-3 text-xs text-ink-200">{children}</pre>;

export const metadata = { title: "NEXUS methodology and data catalog" };

export default function Methodology() {
  return (
    <main className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-ink-800 bg-ink-950/85 backdrop-blur">
        <nav className="mx-auto flex max-w-4xl items-center justify-between px-5 py-3"><Link href="/"><Wordmark /></Link><Link href="/app" className="btn-primary">Launch Demo</Link></nav>
      </header>
      <article className="mx-auto max-w-4xl px-5 py-10">
        <h1 className="text-3xl font-semibold text-white">Methodology and data catalog</h1>
        <p className="mt-3 text-sm text-amber-200">NEXUS is an independent public-data research and decision-support prototype by NNETS LLC. It is not an official product of any bank and uses no confidential or employer data.
          Every number in the app is labeled as observed, derived, modeled, forecast, simulated or assumption.</p>

        <S id="data" t="1. Data sources">
          <table className="w-full text-xs"><thead><tr className="text-left text-ink-400"><th>Source</th><th>Vintage</th><th>Granularity</th><th>Use</th></tr></thead><tbody className="[&_td]:border-t [&_td]:border-ink-800 [&_td]:py-1 [&_td]:pr-2">
            <tr><td>FDIC Summary of Deposits (api.fdic.gov)</td><td>June 30, 2012-2026</td><td>branch point; deposits in $ thousands</td><td>targets, competition, network</td></tr>
            <tr><td>ACS 5-year table-based summary file</td><td>2020-2024</td><td>block group</td><td>current demand index, display</td></tr>
            <tr><td>LEHD LODES8 OD / RAC / WAC</td><td>2012-2024</td><td>2020 census block</td><td>point-in-time model features, commute graph</td></tr>
            <tr><td>Census cartographic counties</td><td>2023</td><td>county polygon</td><td>study-area polyfill</td></tr>
            <tr><td>OpenStreetMap, County Business Patterns</td><td>not ingested</td><td>-</td><td>planned; OSM download host was unreachable from the build environment</td></tr>
          </tbody></table>
          <p>FDIC SOD reports branch-booked deposits once a year. It does not contain customer residence, visits, transactions, account production, consumer/business splits, square footage or profitability, and NEXUS never presents those as observed.
            It covers FDIC-insured institutions only; credit unions (NCUA) are a future, separately validated extension. Branches whose deposits exceed the market's 99.5th percentile are flagged as likely booking offices and excluded from training labels.
            Missing coordinates (179 branch-years) are filled from the same FDIC branch number in the nearest year and flagged; 21 rows without any coordinate are dropped.</p>
        </S>

        <S id="h3" t="2. H3 resolution-9 geography">
          <p>The 13 county polygons are polyfilled at H3 resolution 9 (about 0.105 km² per cell). Cells without a 2020 census-block centroid within one ring are treated as water or non-populated (Lake Michigan) and dropped,
            leaving 122,049 cells. Cells are candidate-eligible only if they contain a block centroid and have residents or jobs; eligibility is an analytical screen, not a verified parcel.
            Parents at resolutions 5-8 are stored for aggregation and map display only. H3 ids are strings end to end.</p>
          <p>ACS additive counts are allocated from block groups to blocks by LODES resident-worker weights (+1 floor), then summed to cells; totals are preserved exactly (population 9,371,595 in and out).
            Medians (household income, home value, age) are never summed or interpolated: each cell carries its dominant block group's median and margin of error.</p>
        </S>

        <S id="features" t="3. Point-in-time features and leakage controls">
          <p>For a forecast origin T (June 30 of year T): LODES features use year T-3; competition uses SOD year T (existing branches) or T-1 (new branches); multiscale k-ring sums at k = 0, 1, 2, 3, 5.
            ACS is not used for historical training because table-based ACS exists only from the 2021 vintage. Existing-branch history uses only deposits at T, T-1 and T-2. New-branch forecasts use only pre-opening inputs.</p>
          <p>Travel time is a <b>proxy</b>: haversine distance × 1.3 circuity ÷ 40 km/h. It is not routed drive time (OSRM/Valhalla are planned).</p>
        </S>

        <S id="gnn" t="4. Graph learning">
          <p>The sparse typed graph has cell nodes with adjacency (651k edges), directed commute flows from LODES OD (top 10 per origin, ≥2 jobs; 183k edges plus reverse) and 8-NN socioeconomic similarity (976k),
            plus branch and bank nodes with hosts/in, owns/of, competes (other banks within k≤3) and sibling (same bank within k≤5) relations. No dense adjacency is ever built.</p>
          <M>{`h_i' = LayerNorm( h_i + Dropout(GELU( W_self h_i + Σ_r α_ir · mean_{j∈N_r(i)} W_r h_j )) )
α_ir = softmax_r( q_t · tanh(W_g M_r(i)) )        (learned per-node gate over relations; commute messages flow-weighted)`}</M>
          <p>Self-supervised pretraining (inspired by Region2Vec and HUGAT, original code) on the 2012 snapshot: directed commute link prediction with separate origin/destination projections, adjacency reconstruction and feature reconstruction, with negative sampling.
            64-dimensional embeddings are then produced inductively for each LODES year. Held-out commute-link AUC: 0.992.</p>
          <p>Supervised models: GraphSAGE (3 layers, 128 hidden, 64 out) on the homogeneous cell graph, and the gated heterogeneous GNN over cells, branches and banks, each with separate existing-branch and new-branch multi-horizon heads,
            trained on per-origin snapshots (2015-2020) built on regional subgraphs (cells within k≤2 of any site).</p>
        </S>

        <S id="validation" t="5. Validation">
          <p>Targets: log1p deposits. Existing branches predict the market-relative change versus origin deposits; end-to-end forecasts add the trailing 5-year market growth known at origin. Splits: train labels ≤ 2020; 2021 labels for early stopping,
            model selection and split-conformal 80% intervals; test origin 2021 with labels 2022-2026 (out-of-time), plus 20% of H3 res-6 areas held out with a buffer ring (spatial). De novo test cohorts opened 2022-2026.</p>
          <p>Benchmarks: naive persistence, trailing market growth, GLM, GLM with spatial lags, XGBoost, XGBoost with graph embeddings, GraphSAGE and HeteroGNN. Metrics: MAE, RMSE, WAPE, bias, R² on the log scale, interval coverage, Moran's I of residuals, ablations and TreeSHAP.
            Results are in NEXUS Monitor. On the out-of-time window, dollar-weighted WAPE favors naive persistence among the tabular models; the HeteroGNN has the lowest WAPE of the learned models and, given realized market growth, beats persistence.
            New-branch forecasts are weak (sparse cohorts); intervals are wide and coverage is below nominal for some models.</p>
        </S>

        <S id="huff" t="6. Spatial interaction (demand allocation)">
          <M>{`a_ij = A_j · exp(−β T_ij)      P_ij = a_ij / (c_i + Σ_k a_ik x_k)      q_ij = D_i P_ij x_j      u_i = D_i c_i / (c_i + Σ_k a_ik x_k)`}</M>
          <p>D_i is a modeled deposit-potential index (ACS aggregate household income + 0.25 × LODES workplace earnings using assumed band earnings), scaled so modeled branch capture equals observed SOD 2026 totals.
            β = 0.10 per proxy minute and a 25% outside-option share are assumptions; c_i is solved by bisection to hit that share. Branch attractiveness A_j is fitted by iterative balancing to reproduce observed deposits (capped at the 99th percentile), so in-sample fit is by construction.
            Each cell considers its 60 nearest facilities within 15 km. Demand is conserved exactly (max error ≈ 1e-9). An out-of-time backtest (A fitted in 2021, network changed to 2026) shows no useful correlation between modeled and observed branch changes,
            so cannibalization outputs are hypotheses, not measured behavior.</p>
        </S>

        <S id="milp" t="7. Optimization (MILP)">
          <p>Exact linearization of the choice model (default), with t_i = 1/(c_i + Σ a_ij o_j) and w_ij = o_j t_i:</p>
          <M>{`max  Σ_j m·AF_j·Σ_i D_i a_ij w_ij − Σ_new (capex + AF·opex) − closure costs + AF·opex savings
s.t. c_i t_i + Σ_j a_ij w_ij = 1                                 ∀ i
     L_i o_j ≤ w_ij ≤ U_i o_j,   t_i − U_i(1−o_j) ≤ w_ij ≤ t_i − L_i(1−o_j)
     L_i = 1/(c_i + Σ_j a_ij),   U_i = 1/c_i
     Σ_i D_i a_ij w_ij ≤ Cap_j o_j          (capacity)
     Σ_f o_cf ≤ 1  (one format per site),  Σ openings ≤ N_open,  Σ closures ≤ N_close,  relocations linked (close j ∧ open k within radius)
     capex + closure costs ≤ budget,  separation o_c + o_c' ≤ 1,  locked branches o_j = 1
     z_i ≤ Σ_{j: T_ij ≤ τ} o_j,   Σ_i pop_i z_i ≥ α Σ_i pop_i   (coverage; α defaults to baseline coverage)`}</M>
          <p>The capacitated formulation (Σ_j q_ij + u_i = D_i, q_ij ≤ D_i p̄_ij o_j, Σ_i q_ij ≤ C_j o_j, market-share bound) is available as a planning approximation. Both are solved with HiGHS with time limits and a feasible warm start (baseline network).
            The solver aggregates demand to H3 res 7 (choice) or res 8 (capacitated); every solution is re-simulated on the full res-9 Huff model, and the linearized t_i is checked against direct computation (errors ~1e-13).
            Results report optimal / time-limited / infeasible / failed status, gap, binding constraints and post-evaluated gross, cannibalized and net incremental deposits. Constraints are never silently relaxed.</p>
          <p>Economics: deposits are balances, so contribution = assumed net deposit margin (default 2.5%) × modeled deposits, discounted (default 8%) over the horizon with an assumed new-branch ramp (55/75/88/95/100%).
            Format capex, opex, capacity and attractiveness multipliers are explicit assumptions. Results are scenario estimates, not profitability.</p>
        </S>

        <S id="limits" t="8. Limitations and responsible use">
          <ul className="list-disc space-y-1 pl-5">
            <li>Regional proof of concept (13 counties). Nationwide coverage is a later ingestion and compute expansion.</li>
            <li>No OSM, CBP or routed travel times in this slice; accessibility uses a distance proxy.</li>
            <li>Historical demographic features come from LODES only; ACS enters current scoring and display.</li>
            <li>Forecasts at hypothetical sites are not opening recommendations or causal estimates; simulations do not imply causal impacts.</li>
            <li>Aggregate public geography only; no protected characteristics are used. Access constraints and monitoring are included to avoid reducing service to underserved areas.</li>
            <li>Independent model review, business validation and confirmation of applicable employment/IP obligations are required before any commercial use.</li>
          </ul>
        </S>
        <S id="refs" t="9. Research foundations">
          <p>KnowSite (Liu et al., 2023, doi:10.1145/3589132.3625640); Lan et al. (2022, doi:10.3390/rs14153579); Zhang et al. (2020, doi:10.24963/ijcai.2020/611); Region2Vec (Luo et al., 2022, doi:10.1145/3511808.3557720);
            HUGAT (Kim &amp; Yoon, 2025, doi:10.1109/ACCESS.2025.3577202); Hierarchical Graph Infomax (Huang et al., 2023); Chen &amp; Strathearn (2020, doi:10.34989/swp-2020-4); Baldassarre et al. (2024, doi:10.1016/j.eswa.2023.122294);
            Zhang &amp; Rushton (2008, doi:10.1016/j.cor.2006.03.002); Hopmans (1986, doi:10.1016/0377-2217(86)90066-4). NEXUS does not claim these papers' results reproduce here.</p>
        </S>
      </article>
    </main>
  );
}
