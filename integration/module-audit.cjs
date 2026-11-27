// Conservative source audit: it records unresolved file modules and source files
// not reached from crate roots. Inline modules and conditional compilation need
// human review; this is not a substitute for Cargo type checking.
const fs = require('fs');
const path = require('path');
const root = path.resolve(process.argv[2] || path.join(__dirname, '..'));
const crates = path.join(root, 'crates');
const visited = new Set();
const errors = [];
const files = [];
const normalize = p => path.relative(root, p).split(path.sep).join('/');

function list(dir, out) {
  if (!fs.existsSync(dir)) return;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const file = path.join(dir, e.name);
    if (e.isDirectory()) list(file, out);
    else if (e.isFile() && e.name.endsWith('.rs')) out.push(file);
  }
}

function visit(file, isCrateRoot = false) {
  file = path.resolve(file);
  if (visited.has(file)) return;
  visited.add(file);
  const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
  const name = path.basename(file, '.rs');
  const moduleDir = isCrateRoot || ['lib', 'main', 'mod'].includes(name)
    ? path.dirname(file) : path.join(path.dirname(file), name);
  for (let i = 0; i < lines.length; i++) {
    const declaration = lines[i].match(/^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z_0-9]*)\s*;/);
    if (!declaration) continue;
    const previous = lines.slice(Math.max(0, i - 4), i).join('\n');
    const explicit = previous.match(/#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]\s*(?:#\[[^\n]*\]\s*)*$/);
    const candidates = explicit
      ? [path.resolve(path.dirname(file), explicit[1])]
      : [path.join(moduleDir, `${declaration[1]}.rs`), path.join(moduleDir, declaration[1], 'mod.rs')];
    const present = candidates.filter(candidate => fs.existsSync(candidate) && fs.statSync(candidate).isFile());
    if (present.length !== 1) {
      errors.push({ file: normalize(file), line: i + 1, module: declaration[1], issue: present.length ? 'ambiguous' : 'missing', candidates: candidates.map(normalize) });
    } else visit(present[0]);
  }
}

for (const entry of fs.readdirSync(crates, { withFileTypes: true })) {
  if (!entry.isDirectory()) continue;
  const crate = path.join(crates, entry.name);
  const src = path.join(crate, 'src');
  list(src, files);
  for (const base of ['lib.rs', 'main.rs']) {
    const file = path.join(src, base);
    if (fs.existsSync(file)) visit(file);
  }
  for (const dir of [path.join(src, 'bin'), path.join(crate, 'tests'), path.join(crate, 'examples')]) {
    if (!fs.existsSync(dir)) continue;
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      if (e.isFile() && e.name.endsWith('.rs')) visit(path.join(dir, e.name), true);
    }
  }
}
const unreferenced = files.filter(file => !visited.has(path.resolve(file))).map(normalize).sort();
console.log(JSON.stringify({ visited: visited.size, moduleErrors: errors, unreferenced }, null, 2));
