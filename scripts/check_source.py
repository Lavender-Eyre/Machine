"""Validate syntax and unchanged production sources in the distribution."""
import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'docs/source_manifest.json').read_text())
errors = []
for row in manifest['files']:
    path = root / row['destination']
    if not path.is_file():
        errors.append('Missing: ' + row['destination'])
        continue
    ast.parse(path.read_text(encoding='utf-8'), filename=row['destination'])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row['packaged_sha256']:
        errors.append('Changed: ' + row['destination'])
    if not row['destination'].startswith('tests/') and digest != row['source_sha256']:
        errors.append('Production source differs from original: ' + row['destination'])
fixture = manifest['fixture']
if hashlib.sha256((root / fixture['path']).read_bytes()).hexdigest() != fixture['sha256']:
    errors.append('Historical test fixture changed')
if errors:
    raise SystemExit('\n'.join(errors))
print(f"Validated {len(manifest['files'])} source/test files and historical fixture.")
