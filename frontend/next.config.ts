import type { NextConfig } from "next";
import { apiBaseUrl } from "./lib/api-base-url";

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
  // Except /api/v1/stream and /api/v1/stream-agentic, which their route handlers in app/api/v1/ pass through as they
  // arrive.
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
