#!/usr/bin/env node
/**
 * Copy vendored browser libraries from node_modules into the directories the
 * site serves (js/, css/, fonts/). Run `npm run vendor` after bumping any
 * version in package.json so the committed files stay in sync.
 */
import { copyFileSync, mkdirSync, readdirSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const nm = join(root, 'node_modules');

const files = [
  ['jquery/dist/jquery.js', 'js/jquery.js'],
  ['jquery/dist/jquery.min.js', 'js/jquery.min.js'],
  ['bootstrap/dist/js/bootstrap.js', 'js/bootstrap.js'],
  ['bootstrap/dist/js/bootstrap.min.js', 'js/bootstrap.min.js'],
  ['bootstrap/dist/css/bootstrap.css', 'css/bootstrap.css'],
  ['bootstrap/dist/css/bootstrap.min.css', 'css/bootstrap.min.css'],
  ['font-awesome/css/font-awesome.min.css', 'css/font-awesome.min.css'],
  ['anchor-js/anchor.min.js', 'js/anchor.min.js'],
  ['gitalk/dist/gitalk.min.js', 'js/gitalk.min.js'],
  ['gitalk/dist/gitalk.css', 'css/gitalk.css'],
];

const dirs = [
  ['bootstrap/dist/fonts', 'fonts'],
  ['font-awesome/fonts', 'fonts'],
];

const copy = (from, to) => {
  mkdirSync(dirname(to), { recursive: true });
  copyFileSync(from, to);
  console.log(`  ${from} -> ${to}`);
};

for (const [from, to] of files) {
  copy(join(nm, from), join(root, to));
}

for (const [fromDir, toDir] of dirs) {
  const srcDir = join(nm, fromDir);
  const dstDir = join(root, toDir);
  mkdirSync(dstDir, { recursive: true });
  for (const entry of readdirSync(srcDir)) {
    const src = join(srcDir, entry);
    if (!statSync(src).isFile()) continue;
    copy(src, join(dstDir, entry));
  }
}

console.log('Vendored assets updated.');
