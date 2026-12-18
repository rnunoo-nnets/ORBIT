import "./globals.css";
import "maplibre-gl/dist/maplibre-gl.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "ORBIT by NNETS: branch network intelligence",
  description: "ORBIT (Operational & Real-Time Branch Intelligence Twin): public-data geospatial decision support for bank branch networks. Independent research prototype by NNETS LLC.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body>{children}</body>
    </html>
  );
}
