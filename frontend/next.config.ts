import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  // better-sqlite3 is a native module; exclude it from the server bundle so
  // Next.js loads it from node_modules at runtime instead of trying to bundle
  // its prebuilt .node binary.
  serverExternalPackages: ['better-sqlite3'],
};

export default nextConfig;
