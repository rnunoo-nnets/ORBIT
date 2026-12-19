export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <linearGradient id="og" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#4f8cff" /><stop offset="1" stopColor="#14b8a6" /></linearGradient>
      </defs>
      <polygon points="16,4 26.4,10 26.4,22 16,28 5.6,22 5.6,10" fill="none" stroke="url(#og)" strokeWidth="2" />
      {[[16,4],[26.4,10],[26.4,22],[16,28],[5.6,22],[5.6,10]].map(([x,y],i)=>(
        <line key={i} x1="16" y1="16" x2={x} y2={y} stroke="#4f8cff" strokeOpacity=".55" strokeWidth="1.2" />
      ))}
      {[[16,4],[26.4,22],[5.6,22]].map(([x,y],i)=>(<circle key={i} cx={x} cy={y} r="1.8" fill="#14b8a6" />))}
      <circle cx="16" cy="16" r="3.2" fill="url(#og)" />
    </svg>
  );
}
export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <Logo />
      <span className="text-lg font-semibold tracking-[0.18em]">NEXUS</span>
      <span className="hidden text-[10px] uppercase tracking-widest text-ink-400 sm:inline">by NNETS</span>
    </span>
  );
}
export function Badge({ s }: { s: "observed" | "forecast" | "modeled" | "simulated" | "derived" | "assumption" }) {
  return <span className={`badge-${s}`}>{s}</span>;
}
