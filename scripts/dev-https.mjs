#!/usr/bin/env node

import { execFileSync, spawn } from 'node:child_process';
import { createPrivateKey, X509Certificate } from 'node:crypto';
import {
  chmodSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync,
} from 'node:fs';
import { createServer } from 'node:http';
import { isIP } from 'node:net';
import { networkInterfaces } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  APPLE_CA_PROFILE_MIME, APPLE_CA_PROFILE_NAME, makeAppleCaProfile,
} from './local-ca-profile.mjs';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const certDir = join(rootDir, '.astra-cert');
const rootKey = join(certDir, 'rootCA-key.pem');
const rootPem = join(certDir, 'rootCA.pem');
const rootDer = join(certDir, 'astra-local-ca.cer');
const serverKey = join(certDir, 'server-key.pem');
const serverPem = join(certDir, 'server.pem');
const caConfig = join(certDir, 'ca.cnf');
const serverConfig = join(certDir, 'server.cnf');
const serverCsr = join(certDir, 'server.csr');
const nextRootKey = join(certDir, '.rootCA-key.next.pem');
const nextRootPem = join(certDir, '.rootCA.next.pem');
const nextServerKey = join(certDir, '.server-key.next.pem');
const nextServerPem = join(certDir, '.server.next.pem');

// Every newly created file starts private. Public certificates are explicitly
// relaxed to 0644 after they have been generated.
process.umask(0o077);

const args = process.argv.slice(2);
const option = (name) => {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error(`${name} requires a value`);
  return args[i + 1];
};
const setupOnly = args.includes('--setup-only');

const privateV4 = (address) => address.startsWith('10.')
  || address.startsWith('192.168.')
  || /^172\.(1[6-9]|2\d|3[01])\./.test(address);

const discoverLanIp = () => {
  const candidates = [];
  for (const [name, addresses] of Object.entries(networkInterfaces())) {
    for (const entry of addresses ?? []) {
      if (entry.family === 'IPv4' && !entry.internal) candidates.push({ name, address: entry.address });
    }
  }
  const physicalPrivate = candidates.filter((x) => /^en\d+$/.test(x.name) && privateV4(x.address));
  const en0 = physicalPrivate.find((x) => x.name === 'en0');
  if (en0) return en0.address;
  if (physicalPrivate.length === 1) return physicalPrivate[0].address;
  if (physicalPrivate.length > 1) {
    throw new Error(`Multiple LAN IPv4 candidates found (${physicalPrivate
      .map((x) => `${x.name}=${x.address}`).join(', ')}). Pass the phone-facing address with --ip.`);
  }
  const privateCandidates = candidates.filter((x) => privateV4(x.address));
  if (privateCandidates.length === 1) return privateCandidates[0].address;
  if (privateCandidates.length > 1) {
    throw new Error(`Multiple private IPv4 candidates found (${privateCandidates
      .map((x) => `${x.name}=${x.address}`).join(', ')}). Pass the phone-facing address with --ip.`);
  }
  return candidates.length === 1 ? candidates[0].address : undefined;
};

const lanIp = option('--ip') ?? process.env.ASTRA_LAN_IP ?? discoverLanIp();
if (!lanIp || isIP(lanIp) !== 4) throw new Error('No LAN IPv4 found. Pass one with --ip 192.168.x.x.');

const commandText = (command, commandArgs) => `${command} ${commandArgs.join(' ')}`;
const run = (command, commandArgs, options = {}) => {
  try {
    return execFileSync(command, commandArgs, {
      cwd: certDir,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      ...options,
    }).trim();
  } catch (error) {
    const stderr = error && typeof error === 'object' && 'stderr' in error
      ? String(error.stderr).trim() : '';
    throw new Error(`${commandText(command, commandArgs)} failed${stderr ? `:\n${stderr}` : ''}`);
  }
};

const localHostName = () => {
  try {
    const name = execFileSync('scutil', ['--get', 'LocalHostName'], { encoding: 'utf8' }).trim();
    if (/^[A-Za-z0-9-]+$/.test(name)) return `${name.toLowerCase()}.local`;
  } catch { /* fall through */ }
  return 'localhost';
};
const bonjourName = localHostName();

const certificate = (path) => new X509Certificate(readFileSync(path));
const assertKeyMatches = (certPath, keyPath, label) => {
  const cert = certificate(certPath);
  if (!cert.checkPrivateKey(createPrivateKey(readFileSync(keyPath)))) {
    throw new Error(`${label} certificate and private key do not match.`);
  }
  return cert;
};

mkdirSync(certDir, { recursive: true, mode: 0o700 });
chmodSync(certDir, 0o700);
for (const path of [nextRootKey, nextRootPem, nextServerKey, nextServerPem]) {
  if (existsSync(path)) rmSync(path);
}

const hasRootKey = existsSync(rootKey);
const hasRootCert = existsSync(rootPem);
if (hasRootKey !== hasRootCert) {
  throw new Error(`Incomplete CA state in ${certDir}. Preserve any needed files, then remove the directory and retry.`);
}

let createdRoot = false;
if (!hasRootKey) {
  writeFileSync(caConfig, `[req]
prompt = no
distinguished_name = dn
x509_extensions = v3_ca

[dn]
CN = Astra Local Development CA
O = Astra Local Development

[v3_ca]
basicConstraints = critical, CA:true, pathlen:0
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always,issuer
`);
  for (const path of [nextRootKey, nextRootPem]) {
    if (existsSync(path)) rmSync(path);
  }
  run('openssl', ['genrsa', '-out', nextRootKey, '2048']);
  chmodSync(nextRootKey, 0o600);
  run('openssl', ['req', '-x509', '-new', '-sha256', '-days', '3650',
    '-key', nextRootKey, '-out', nextRootPem, '-config', caConfig]);
  const nextRoot = assertKeyMatches(nextRootPem, nextRootKey, 'New root CA');
  if (!nextRoot.ca) throw new Error('New root certificate is not a CA certificate.');
  run('openssl', ['verify', '-CAfile', nextRootPem, nextRootPem]);
  renameSync(nextRootKey, rootKey);
  renameSync(nextRootPem, rootPem);
  createdRoot = true;
}

const root = assertKeyMatches(rootPem, rootKey, 'Root CA');
if (!root.ca) throw new Error('Root certificate is not a CA certificate.');
run('openssl', ['verify', '-CAfile', rootPem, rootPem]);
chmodSync(rootKey, 0o600);

run('openssl', ['x509', '-in', rootPem, '-outform', 'der', '-out', rootDer]);
chmodSync(rootPem, 0o644);
chmodSync(rootDer, 0o644);

const serverIdentityMatches = () => {
  if (!existsSync(serverPem) || !existsSync(serverKey)) return false;
  try {
    run('openssl', ['x509', '-in', serverPem, '-noout', '-checkend', '604800']);
    const cert = assertKeyMatches(serverPem, serverKey, 'Server');
    run('openssl', ['verify', '-purpose', 'sslserver', '-CAfile', rootPem, serverPem]);
    return !cert.ca
      && cert.checkHost('localhost') === 'localhost'
      && cert.checkHost(bonjourName) === bonjourName
      && cert.checkIP('127.0.0.1') === '127.0.0.1'
      && cert.checkIP('::1') === '::1'
      && cert.checkIP(lanIp) === lanIp;
  } catch {
    return false;
  }
};

let issuedLeaf = false;
if (!serverIdentityMatches()) {
  writeFileSync(serverConfig, `[req]
prompt = no
distinguished_name = dn
req_extensions = req_ext

[dn]
CN = ${bonjourName}
O = Astra Local Development

[req_ext]
subjectAltName = @alt_names

[v3_server]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid,issuer
subjectAltName = @alt_names

[alt_names]
DNS.1 = localhost
DNS.2 = ${bonjourName}
IP.1 = 127.0.0.1
IP.2 = ::1
IP.3 = ${lanIp}
`);
  for (const path of [nextServerKey, nextServerPem]) {
    if (existsSync(path)) rmSync(path);
  }
  run('openssl', ['genrsa', '-out', nextServerKey, '2048']);
  chmodSync(nextServerKey, 0o600);
  run('openssl', ['req', '-new', '-sha256', '-key', nextServerKey,
    '-out', serverCsr, '-config', serverConfig]);
  run('openssl', ['x509', '-req', '-sha256', '-days', '397',
    '-in', serverCsr, '-CA', rootPem, '-CAkey', rootKey,
    '-set_serial', String(Date.now()), '-out', nextServerPem,
    '-extfile', serverConfig, '-extensions', 'v3_server']);
  assertKeyMatches(nextServerPem, nextServerKey, 'New server');
  run('openssl', ['verify', '-purpose', 'sslserver', '-CAfile', rootPem, nextServerPem]);
  renameSync(nextServerKey, serverKey);
  renameSync(nextServerPem, serverPem);
  chmodSync(serverKey, 0o600);
  chmodSync(serverPem, 0o644);
  issuedLeaf = true;
}

assertKeyMatches(serverPem, serverKey, 'Server');
run('openssl', ['verify', '-purpose', 'sslserver', '-CAfile', rootPem, serverPem]);
chmodSync(serverKey, 0o600);
const fingerprint = run('openssl', ['x509', '-in', rootPem, '-noout', '-fingerprint', '-sha256'])
  .replace(/^sha256 Fingerprint=/i, '');

for (const temporary of [caConfig, serverConfig, serverCsr]) {
  if (existsSync(temporary)) rmSync(temporary);
}

const httpsPort = Number(option('--port') ?? process.env.ASTRA_HTTPS_PORT ?? 5204);
const installPort = Number(option('--install-port') ?? process.env.ASTRA_CA_PORT ?? 5205);
for (const [label, port] of [['HTTPS', httpsPort], ['certificate installer', installPort]]) {
  if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error(`${label} port is invalid: ${port}`);
}
if (httpsPort === installPort) throw new Error('HTTPS and certificate-installer ports must differ.');

console.log(`\nAstra private LAN trust${createdRoot ? ' (new CA)' : ''}${issuedLeaf ? ' (server certificate issued)' : ''}`);
console.log(`  LAN IPv4:       ${lanIp}`);
console.log(`  Bonjour name:   ${bonjourName}`);
console.log(`  CA fingerprint: ${fingerprint}`);
console.log(`  CA private key: ${rootKey} (never served; mode 0600)`);

if (setupOnly) {
  console.log(`  Public CA:      ${rootDer}\n`);
  process.exit(0);
}

const installHtml = `<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Install Astra development CA</title>
<style>body{font:16px system-ui;line-height:1.5;max-width:42rem;margin:3rem auto;padding:0 1.25rem;color:#191622}a{display:inline-block;padding:.8rem 1rem;border-radius:.55rem;background:#5944b8;color:white;text-decoration:none}code{overflow-wrap:anywhere}</style>
<h1>Install Astra development CA</h1>
<p>This server exposes only the public CA certificate. Its private key remains on the development Mac.</p>
<p><a href="/${APPLE_CA_PROFILE_NAME}">Download iPhone CA profile</a></p>
<ol><li>Allow the profile download and install it within eight minutes in <b>Settings → Profile Downloaded</b>. If Stolen Device Protection blocks profiles outside a familiar location, temporarily disable it and re-enable it afterward.</li><li>Enable it in <b>Settings → General → About → Certificate Trust Settings → Enable full trust for root certificates</b>.</li><li>Open <a href="https://${bonjourName}:${httpsPort}/">https://${bonjourName}:${httpsPort}/</a> (or <code>https://${lanIp}:${httpsPort}/</code>).</li></ol>
<p>CA SHA-256 fingerprint:<br><code>${fingerprint}</code></p>`;
const appleCaProfile = makeAppleCaProfile(readFileSync(rootDer));

const installer = createServer((request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, { Allow: 'GET, HEAD', 'Content-Type': 'text/plain; charset=utf-8' });
    response.end('Method not allowed');
    return;
  }
  let path;
  try {
    path = new URL(request.url ?? '/', `http://${lanIp}:${installPort}`).pathname;
  } catch {
    response.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    response.end('Bad request');
    return;
  }
  const send = (body) => response.end(request.method === 'HEAD' ? undefined : body);
  if (path === '/') {
    response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    send(installHtml);
  } else if (path === `/${APPLE_CA_PROFILE_NAME}`) {
    response.writeHead(200, {
      'Content-Type': APPLE_CA_PROFILE_MIME,
      'Content-Disposition': `attachment; filename="${APPLE_CA_PROFILE_NAME}"`,
    });
    send(appleCaProfile);
  } else if (path === '/astra-local-ca.cer') {
    response.writeHead(200, {
      'Content-Type': 'application/pkix-cert',
      'Content-Disposition': 'attachment; filename="astra-local-ca.cer"',
    });
    send(readFileSync(rootDer));
  } else {
    response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    send('Not found');
  }
});

let vite = null;
installer.on('error', (error) => {
  console.error(`Certificate installer failed: ${error.message}`);
  if (vite && !vite.killed) vite.kill('SIGTERM');
  process.exitCode = 1;
});
installer.listen(installPort, lanIp, () => {
  console.log(`\n1. On the iPhone open: http://${lanIp}:${installPort}/`);
  console.log('2. Install the profile and separately enable full root trust.');
  console.log(`3. Open Astra:        https://${bonjourName}:${httpsPort}/`);
  console.log(`   IP fallback:       https://${lanIp}:${httpsPort}/\n`);
  console.log(`   If a plain Vite server is already running, CA-page fallback: http://${lanIp}:5199/install-ca\n`);
});

const viteBin = join(rootDir, 'node_modules', 'vite', 'bin', 'vite.js');
vite = spawn(process.execPath, [viteBin, '--host', '0.0.0.0', '--port', String(httpsPort),
  '--strictPort', '--mode', 'lan-https'], {
  cwd: rootDir,
  env: { ...process.env, ASTRA_LAN_HOST: bonjourName },
  stdio: 'inherit',
});

const shutdown = () => {
  installer.close();
  if (vite && !vite.killed) vite.kill('SIGTERM');
};
process.once('SIGINT', shutdown);
process.once('SIGTERM', shutdown);
vite.once('error', (error) => {
  console.error(`Vite failed to start: ${error.message}`);
  installer.close();
  process.exitCode = 1;
});
vite.once('exit', (code, signal) => {
  installer.close();
  if (signal) process.kill(process.pid, signal);
  else process.exitCode = code ?? 1;
});
