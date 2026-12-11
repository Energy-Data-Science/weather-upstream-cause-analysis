"""Download and verify the versioned data release; authenticate with gh for private access."""
from pathlib import Path
import argparse,hashlib,json,subprocess,tarfile
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-dir',type=Path,help='Use local release files instead of downloading')
    p.add_argument('--bundle',choices=['all','inputs','prepared','forecasts'],default='all')
    args=p.parse_args();cfg=json.loads((ROOT/'config/data_release.json').read_text())
    folder=args.archive_dir or ROOT/'.build/downloads';folder.mkdir(parents=True,exist_ok=True)
    for asset in cfg['assets']:
        if args.bundle!='all' and asset['bundle']!=args.bundle:continue
        file=folder/asset['name']
        if not file.exists():
            subprocess.run(['gh','release','download',cfg['tag'],'--repo',cfg['repository'],'--pattern',asset['name'],'--dir',str(folder)],check=True)
        if file.stat().st_size!=asset['bytes'] or sha(file)!=asset['sha256']:
            raise ValueError(f'Checksum mismatch: {file.name}')
        with tarfile.open(file,'r:gz') as archive:
            # Python's data filter rejects traversal paths and unsafe links.
            archive.extractall(ROOT,filter='data')
        print(f'Verified and extracted {file.name}',flush=True)
    subprocess.run([__import__('sys').executable,str(ROOT/'scripts/verify_data.py'),'--bundle',args.bundle],check=True)
if __name__=='__main__':main()
