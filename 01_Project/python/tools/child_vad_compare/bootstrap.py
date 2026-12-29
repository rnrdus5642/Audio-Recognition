"""Download a pinned official wheel into this experiment only, with SHA verification."""
import json
import urllib.request
import zipfile
from common import OUT, write, sha, safe


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata_url = 'https://pypi.org/pypi/silero-vad/6.3/json'
    metadata = json.load(urllib.request.urlopen(metadata_url, timeout=60))
    wheel = next(row for row in metadata['urls'] if row['filename'].endswith('.whl'))
    assert wheel['url'].startswith('https://files.pythonhosted.org/')
    archive = OUT / wheel['filename']
    if not archive.exists():
        urllib.request.urlretrieve(wheel['url'], archive)
    assert sha(archive) == wheel['digests']['sha256']
    vendor = OUT / 'vendor'
    vendor.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for name in package.namelist():
            target = safe(vendor / name)
            assert target.is_relative_to(vendor.resolve())
        package.extractall(vendor)
    manifest = {'version': metadata['info']['version'], 'metadata_url': metadata_url,
                'wheel_url': wheel['url'], 'wheel_sha256': sha(archive), 'wheel_bytes': archive.stat().st_size,
                'files': {str(p.relative_to(vendor)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                          for p in vendor.rglob('*') if p.is_file()},
                'source': 'https://github.com/snakers4/silero-vad', 'installed_into_shared_environment': False}
    write(OUT / 'vad-provenance.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('version', 'wheel_bytes', 'wheel_sha256')}), flush=True)


if __name__ == '__main__':
    main()
