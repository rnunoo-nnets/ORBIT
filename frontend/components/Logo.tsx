export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <linearGradient id="og" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#4f8cff" /><stop offset="1" stopColor="#14b8a6" /></linearGradient>
      </defs>
      <polygon points="16,4 26.4,10 26.4,22 16,28 5.6,22 5.6,10" fill="none" stroke="url(#og)" strokeWidth="2" />
      <ellipse cx="16" cy="16" rx="13" ry="5.2" fill="none" stroke="#4f8cff" strokeOpacity=".55" strokeWidth="1.2" transform="rotate(-28 16 16)" />
      <circle cx="16" cy="16" r="3.2" fill="url(#og)" />
      <circle cx="27" cy="10.6" r="1.8" fill="#14b8a6" />
    </svg>
  );
}
export function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <Logo />
      <span className="text-lg font-semibold tracking-[0.18em]">ORBIT</span>
      <span className="hidden text-[10px] uppercase tracking-widest text-ink-400 sm:inline">by NNETS</span>
    </span>
  );
}
export function Badge({ s }: { s: "observed" | "forecast" | "modeled" | "simulated" | "derived" | "assumption" }) {
  return <span className={`badge-${s}`}>{s}</span>;
}
