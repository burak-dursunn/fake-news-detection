"""Build a reviewable Colab bundle containing only explicitly allowed files."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def build():
    paths = [ROOT / 'src/__init__.py', ROOT / 'configs/verification_sources.json',
             ROOT / 'requirements-rag.txt', ROOT / 'configs/rag_claims_100.json']
    paths += sorted((ROOT / 'src/verification').glob('*.py'))
    paths += [ROOT / 'tests/test_verification.py']
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths}
    destination = ROOT / 'artifacts/rag_colab/rag_colab_source.zip'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(destination)
    print('Bundle SHA256:', hashlib.sha256(destination.read_bytes()).hexdigest())
    return destination

if __name__ == '__main__':
    build()
