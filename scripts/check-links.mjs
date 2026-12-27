#!/usr/bin/env node
/**
 * Minimal internal link checker for the built site (`_site`).
 * Verifies that every root-relative / relative href and src points at a file
 * that exists in the build output. External links are not fetched.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const siteDir = join(root, '_site');

if (!existsSync(siteDir)) {
  console.error('_site not found — run `bundle exec jekyll build` first.');
  process.exit(1);
}

const walk = (dir, out = []) => {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) walk(full, out);
    else if (entry.endsWith('.html')) out.push(full);
  }
  return out;
};

const isExternal = (url) =>
  /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(url);

const targetExists = (pathname) => {
  const clean = decodeURIComponent(pathname);
  const candidates = [];
  if (clean.endsWith('/')) {
    candidates.push(join(siteDir, clean, 'index.html'));
  } else {
    candidates.push(join(siteDir, clean));
    candidates.push(join(siteDir, clean, 'index.html'));
    candidates.push(join(siteDir, `${clean}.html`));
  }
  return candidates.some((candidate) => existsSync(candidate) && statSync(candidate).isFile());
};

const missing = [];
let checked = 0;

for (const file of walk(siteDir)) {
  const html = readFileSync(file, 'utf8');
  const attrRe = /\b(?:href|src)\s*=\s*["']([^"']+)["']/gi;
  let match;
  while ((match = attrRe.exec(html))) {
    let url = match[1].trim();
    if (!url || url.startsWith('#') || isExternal(url)) continue;
    url = url.split('#')[0].split('?')[0];
    if (!url) continue;

    let pathname = url;
    if (!url.startsWith('/')) {
      const base = '/' + relative(siteDir, dirname(file)).split(sep).join('/');
      pathname = resolve(base, url).split(sep).join('/');
    }
    // Normalize "." and ".." segments for root-relative paths
    pathname = resolve('/', pathname).split(sep).join('/');

    checked += 1;
    if (!targetExists(pathname)) {
      missing.push(`${relative(root, file)} -> ${match[1]}`);
    }
  }
}

console.log(`Checked ${checked} internal links in ${walk(siteDir).length} HTML files.`);
if (missing.length) {
  console.error(`\nFound ${missing.length} broken internal link(s):`);
  for (const item of missing) console.error(`  ${item}`);
  process.exit(1);
}
console.log('All internal links resolve.');
