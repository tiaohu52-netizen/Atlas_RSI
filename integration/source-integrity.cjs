const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const root = path.resolve(__dirname, '..');
const sourceRoot = path.join(root, '.sources');
const inv = JSON.parse(fs.readFileSync(path.join(sourceRoot, 'analysis', 'inventory.json'), 'utf8'));
const locations = {
  integrated: 'atlas-integrated-before-merge',
  full: 'atlas-20261020-full',
  engine: 'atlas-engine-20261021',
  merged: 'reconstruction/merged',
  rebuilt: 'reconstruction/rebuilt',
};
const digest = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const snapshots = {};
for (const [name, relative] of Object.entries(locations)) {
  const problems = [];
  let checked = 0;
  for (const [file, expected] of Object.entries(inv.maps[name])) {
    if (!expected.sha256) { problems.push({ file, reason: 'special file excluded from hash inventory' }); continue; }
    const saved = path.join(sourceRoot, ...relative.split('/'), ...file.split('/'));
    if (!fs.existsSync(saved)) problems.push({ file, reason: 'missing' });
    else if (digest(saved) !== expected.sha256) problems.push({ file, reason: 'hash mismatch' });
    checked++;
  }
  snapshots[name] = { checked, problems };
}
const archives = {};
for (const name of ['atlas_code_20261026.tar.gz', 'atlas-engine_20261021.tar.gz']) {
  const saved = path.join(sourceRoot, 'archives', name);
  const original = path.join(root, '..', name);
  archives[name] = { sha256: digest(saved), matchesOriginal: fs.existsSync(original) ? digest(saved) === digest(original) : null };
}
console.log(JSON.stringify({ snapshots, archives, excludedByInventory: inv.excluded }, null, 2));
