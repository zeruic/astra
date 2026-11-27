#!/usr/bin/env node
/* Writes the public snapshot of this repository into a directory.

   The public repository holds snapshots, not this repository's history: one
   commit per release. A snapshot is the code: every committed file except
   the development records under docs/ and the few files that only serve
   the private development repository (EXCLUDED below). The target may
   already be a clone of the public repository: its .git is kept and
   everything else is replaced, so `git status` there shows exactly what
   the release changes.

     node scripts/make-public-snapshot.mjs <target-dir> [--rev <rev>] [--worktree]

   --rev        the commit to export (default HEAD)
   --worktree   export the working tree instead (tracked and new files as
                they are on disk), to review a release before committing it

   The export is refused if it contains something that must not be public
   (FORBIDDEN below): a home-directory path, a machine name, a key. */
import { execFileSync } from 'node:child_process';
import {
  cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync,
  writeFileSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const option = (name) => { const i = args.indexOf(name); return i < 0 ? null : args.splice(i, 2)[1]; };
const flag = (name) => { const i = args.indexOf(name); if (i < 0) return false; args.splice(i, 1); return true; };
const rev = option('--rev') ?? 'HEAD';
const fromWorktree = flag('--worktree');
const target = args[0] && resolve(args[0]);
if (!target) {
  console.error('usage: node scripts/make-public-snapshot.mjs <target-dir> [--rev <rev>] [--worktree]');
  process.exit(2);
}

/* Not part of a release: the development log and the design and handoff
   documents (the public repository is the code), and the workflow of the
   private repository's preview mirror. A name ending in / is a directory. */
const EXCLUDED = [
  'docs/',
  '.github/',
];
const excluded = (file) => EXCLUDED.some((e) => (e.endsWith('/') ? file.startsWith(e) : file === e));
/* What a public file must not contain. */
const FORBIDDEN = [
  [/\/Users\/[A-Za-z0-9._-]+/, 'a home-directory path'],
  [/[A-Za-z0-9-]+-(macbook|imac|mac-mini|mac-studio)[A-Za-z0-9-]*\.local/i, 'a machine name'],
  [/BEGIN [A-Z ]*PRIVATE KEY/, 'a private key'],
  [/\b(ghp_|github_pat_)[A-Za-z0-9_]{20,}/, 'a GitHub token'],
];

const git = (...a) => execFileSync('git', a, { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28 });
const files = (fromWorktree
  ? git('ls-files', '-z', '-c', '-o', '--exclude-standard')
  : git('ls-tree', '-r', '-z', '--name-only', rev))
  .split('\0').filter((f) => f && !excluded(f))
  // A file deleted in the working tree is still listed by ls-files.
  .filter((f) => !fromWorktree || existsSync(join(root, f)));

if (existsSync(target)) {
  for (const entry of readdirSync(target)) {
    if (entry !== '.git') rmSync(join(target, entry), { recursive: true, force: true });
  }
}
mkdirSync(target, { recursive: true });

const problems = [];
for (const file of files) {
  const out = join(target, file);
  mkdirSync(dirname(out), { recursive: true });
  if (fromWorktree) {
    cpSync(join(root, file), out);
  } else {
    // The blob as bytes, so that a binary file survives.
    writeFileSync(out, execFileSync('git', ['cat-file', 'blob', `${rev}:${file}`],
      { cwd: root, maxBuffer: 1 << 28 }));
  }
  if (file === 'scripts/make-public-snapshot.mjs' || statSync(out).size > 4e6) continue;
  const text = readFileSync(out, 'utf8');
  for (const [pattern, what] of FORBIDDEN) {
    const found = pattern.exec(text);
    if (found) problems.push(`${file}: ${what} (${found[0].slice(0, 40)})`);
  }
}

const source = fromWorktree
  ? `the working tree on ${git('rev-parse', '--short', 'HEAD').trim()}`
  : git('rev-parse', '--short', rev).trim();
if (problems.length) {
  console.error(`Not publishable, ${problems.length} problem(s):\n  ${problems.join('\n  ')}`);
  process.exit(1);
}
console.log(`${files.length} files from ${source} written to ${target}`);
