import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function readBackendApiKey() {
  if (process.env.ENDPOINT_API_KEY) {
    return process.env.ENDPOINT_API_KEY.trim();
  }
  const envPath = path.resolve(__dirname, '../backend/.env');
  try {
    const content = fs.readFileSync(envPath, 'utf-8');
    for (const line of content.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const match = trimmed.match(/^ENDPOINT_API_KEY\s*=\s*(.*)$/);
      if (match) {
        return match[1].trim().replace(/^['"]|['"]$/g, '');
      }
    }
  } catch {
    // No backend/.env present
  }
  return '';
}

const backendApiKey = readBackendApiKey();

// Dev server proxies let the browser talk to local RAG API (:8000)
// and local Gemma llama.cpp server (:1235) without CORS errors.
// When ENDPOINT_API_KEY is set in backend/.env, it is attached server-side
// by the dev proxy if the client did not provide an X-API-Key header.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api/rag': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/rag/, ''),
        configure: (proxy) => {
          proxy.on('proxyReq', (proxyReq) => {
            if (backendApiKey && !proxyReq.getHeader('x-api-key')) {
              proxyReq.setHeader('X-API-Key', backendApiKey);
            }
          });
        },
      },
      '/api/gemma': {
        target: 'http://127.0.0.1:1235',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/gemma/, ''),
      },
    },
  },
});
