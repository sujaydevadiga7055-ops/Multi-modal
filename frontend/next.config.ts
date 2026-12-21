import type { NextConfig } from "next";

const config: NextConfig = {
  poweredByHeader: false,
  devIndicators: false,
  experimental: { proxyClientMaxBodySize: "52mb" },
  async rewrites() {
    const api = process.env.DEEPSHIELD_API ?? "http://127.0.0.1:8010";
    return { fallback: [{ source: "/api/:path*", destination: `${api}/api/:path*` }] };
  },
};
export default config;
