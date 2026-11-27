const assert = require('assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const { test } = require('node:test');

const audit = path.resolve(__dirname, '..', 'module-audit.cjs');

test('finds root test modules, missing/ambiguous modules, and unreferenced source', () => {
  const parent = fs.realpathSync(os.tmpdir());
  const workspace = fs.mkdtempSync(path.join(parent, 'atlas-module-audit-'));
  const write = (name, content) => {
    const file = path.join(workspace, ...name.split('/'));
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, content);
  };
  try {
    write('crates/demo/src/lib.rs', 'mod present;\nmod missing;\nmod ambiguous;\n');
    write('crates/demo/src/present.rs', 'pub fn present() {}\n');
    write('crates/demo/src/ambiguous.rs', '');
    write('crates/demo/src/ambiguous/mod.rs', '');
    write('crates/demo/src/orphan.rs', 'pub fn orphan() {}\n');
    write('crates/demo/tests/example.rs', 'mod common;\n');
    write('crates/demo/tests/common/mod.rs', '');
    const result = spawnSync(process.execPath, [audit, workspace], { encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    const report = JSON.parse(result.stdout);
    assert.deepEqual(report.moduleErrors.map(e => [e.module, e.issue]).sort(), [
      ['ambiguous', 'ambiguous'], ['missing', 'missing'],
    ]);
    assert(report.unreferenced.includes('crates/demo/src/orphan.rs'));
    assert(!report.unreferenced.includes('crates/demo/src/present.rs'));
  } finally {
    if (path.dirname(workspace) !== parent || !path.basename(workspace).startsWith('atlas-module-audit-')) {
      throw new Error('Refusing to remove a path outside the temporary fixture directory');
    }
    fs.rmSync(workspace, { recursive: true });
  }
});
