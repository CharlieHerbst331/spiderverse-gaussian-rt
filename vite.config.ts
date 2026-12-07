import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vite';

function readModalUrl(): string {
  const envUrl = process.env.VITE_MODAL_URL?.trim();
  if (envUrl) return envUrl.replace(/\/+$/, '');
  try {
    const file = path.resolve(process.cwd(), '.modal_url');
    if (fs.existsSync(file)) {
      const txt = fs.readFileSync(file, 'utf8').trim();
      if (txt) return txt.replace(/\/+$/, '');
    }
  } catch {
    // Ignore missing .modal_url during initial setup
  }
  return '';
}

export default defineConfig({
  server: {
    port: 5173,
    host: '127.0.0.1',
  },
  define: {
    'import.meta.env.VITE_MODAL_URL': JSON.stringify(readModalUrl()),
  },
  plugins: [
    {
      name: 'spiderverse-modal-url',
      configureServer(server) {
        server.middlewares.use('/__modal_url', (_req, res) => {
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ url: readModalUrl() }));
        });
      },
    },
  ],
});
