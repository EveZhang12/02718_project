"""Read-only verification of every file in the final delivery manifest."""
from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'provenance/delivery_manifest.json').read_text(encoding='utf-8'))
failures=[]
for item in manifest['files']:
    path=root/item['path']
    if not path.is_file() or path.stat().st_size!=item['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        failures.append(item['path'])
print(json.dumps({'all_passed':not failures,'files_checked':len(manifest['files']),'failures':failures},indent=2))
raise SystemExit(bool(failures))
