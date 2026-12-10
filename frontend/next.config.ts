import type { NextConfig } from "next";

// The browser reaches the API only through this server, so the API needs no CORS.
const apiBaseUrl = process.env.API_BASE_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  // Errors still show; the idle badge would sit over the Conversations.
  devIndicators: false,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  // A path is forwarded with its trailing slash, which /api/v1/papers/ and /api/v1/hybrid-search/ end in. Without it,
  // the API would redirect the browser to itself.
  skipTrailingSlashRedirect: true,
  async rewrites() {
    return [
      {
        source: "/api/v1/:path+/",
        destination: `${apiBaseUrl}/api/v1/:path+/`,
      },
      {
        source: "/api/v1/:path*",
        destination: `${apiBaseUrl}/api/v1/:path*`,
      },
    ];
  },
};

export default nextConfig;
