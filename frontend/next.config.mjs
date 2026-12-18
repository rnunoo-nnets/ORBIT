const API = process.env.ORBIT_API_ORIGIN || "http://127.0.0.1:8000";
/** @type {import('next').NextConfig} */
export default {
  reactStrictMode: true,
  output: "standalone",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};
