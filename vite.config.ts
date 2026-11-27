import { X509Certificate } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import type { Plugin } from 'vite';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  APPLE_CA_PROFILE_MIME, APPLE_CA_PROFILE_NAME, makeAppleCaProfile,
} from './scripts/local-ca-profile.mjs';

const caBootstrapPlugin = (certDir: string): Plugin => ({
  name: 'astra-ca-bootstrap',
  configureServer(server) {
    server.middlewares.use((request, response, next) => {
      let path: string;
      try {
        path = new URL(request.url ?? '/', 'http://localhost').pathname;
      } catch {
        next();
        return;
      }
      if (path !== '/install-ca' && path !== `/${APPLE_CA_PROFILE_NAME}`
        && path !== '/astra-local-ca.cer') {
        next();
        return;
      }

      const rootDer = resolve(certDir, 'astra-local-ca.cer');
      const rootPem = resolve(certDir, 'rootCA.pem');
      if (!existsSync(rootDer) || !existsSync(rootPem)) {
        response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        response.end('Run npm run setup:https first.');
        return;
      }
      response.setHeader('Cache-Control', 'no-store');
      response.setHeader('X-Content-Type-Options', 'nosniff');
      if (request.method !== 'GET' && request.method !== 'HEAD') {
        response.writeHead(405, { Allow: 'GET, HEAD', 'Content-Type': 'text/plain; charset=utf-8' });
        response.end('Method not allowed');
        return;
      }
      const send = (body: string | Buffer) => response.end(request.method === 'HEAD' ? undefined : body);
      if (path === `/${APPLE_CA_PROFILE_NAME}`) {
        response.writeHead(200, {
          'Content-Type': APPLE_CA_PROFILE_MIME,
          'Content-Disposition': `attachment; filename="${APPLE_CA_PROFILE_NAME}"`,
        });
        send(makeAppleCaProfile(readFileSync(rootDer)));
        return;
      }
      if (path === '/astra-local-ca.cer') {
        response.writeHead(200, {
          'Content-Type': 'application/pkix-cert',
          'Content-Disposition': 'attachment; filename="astra-local-ca.cer"',
        });
        send(readFileSync(rootDer));
        return;
      }

      const fingerprint = new X509Certificate(readFileSync(rootPem)).fingerprint256;
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      send(`<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Install Astra development CA</title>
<style>body{font:16px system-ui;line-height:1.5;max-width:42rem;margin:3rem auto;padding:0 1.25rem;color:#191622}a{display:inline-block;padding:.8rem 1rem;border-radius:.55rem;background:#5944b8;color:white;text-decoration:none}code{overflow-wrap:anywhere}</style>
<h1>Install Astra development CA</h1>
<p>This Vite fallback exposes only the public CA certificate. Its private key remains on the development Mac.</p>
<p><a href="/${APPLE_CA_PROFILE_NAME}">Download iPhone CA profile</a></p>
<ol><li>Install it within eight minutes in <b>Settings → Profile Downloaded</b>. If Stolen Device Protection blocks profiles outside a familiar location, temporarily disable it and re-enable it afterward.</li><li>Enable it in <b>Settings → General → About → Certificate Trust Settings</b>.</li><li>Open the HTTPS Astra URL printed by <code>npm run dev:https</code>.</li></ol>
<p>CA SHA-256 fingerprint:<br><code>${fingerprint}</code></p>`);
    });
  },
});

const sourceProvenance = (projectRoot: string) => {
  try {
    const sourceRevision = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd: projectRoot, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    }).trim().slice(0, 128);
    const status = execFileSync('git', ['status', '--porcelain=v1'], {
      cwd: projectRoot, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    });
    return { sourceRevision, sourceDirty: status.trim().length > 0 };
  } catch {
    return { sourceRevision: 'unavailable', sourceDirty: null };
  }
};

export default defineConfig(({ mode, command }) => {
  const lanHttps = mode === 'lan-https';
  const projectRoot = dirname(fileURLToPath(import.meta.url));
  const certDir = resolve(projectRoot, '.astra-cert');
  const source = sourceProvenance(projectRoot);
  return {
    plugins: [react(), tailwindcss(), caBootstrapPlugin(certDir)],
    server: {
      port: 5199,
      // HTTPS skips Vite's HTTP host middleware, but its HMR WebSocket still
      // validates Host. Allow only the exact Bonjour identity issued by the
      // LAN certificate instead of opening the socket to every hostname.
      allowedHosts: lanHttps && process.env.ASTRA_LAN_HOST
        ? [process.env.ASTRA_LAN_HOST]
        : undefined,
      fs: {
        // Keep Vite's defaults and make the private directory boundary
        // explicit. The public CA routes above bypass filesystem serving.
        deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/.astra-cert/**'],
      },
      https: lanHttps ? {
        key: readFileSync(resolve(certDir, 'server-key.pem')),
        cert: readFileSync(resolve(certDir, 'server.pem')),
      } : undefined,
    },
    define: {
      'import.meta.env.VITE_SOURCE_REVISION': JSON.stringify(source.sourceRevision),
      'import.meta.env.VITE_SOURCE_DIRTY': JSON.stringify(source.sourceDirty),
      'import.meta.env.VITE_BUILD_COMMAND': JSON.stringify(command),
    },
  };
});
