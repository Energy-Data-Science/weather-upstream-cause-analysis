"""Verify downloaded data against the committed SHA-256 manifest."""
from pathlib import Path
import argparse,csv,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',default='all');args=p.parse_args()
    checked=0;bad=[]
    with (ROOT/'config/data_files.csv').open() as f:
        for r in csv.DictReader(f):
            if args.bundle!='all' and r['bundle']!=args.bundle:continue
            file=ROOT/r['path'];h=hashlib.sha256()
            if not file.exists():bad.append(f'Missing: {r["path"]}');continue
            with file.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            if file.stat().st_size!=int(r['bytes']) or h.hexdigest()!=r['sha256']:bad.append(f'Mismatch: {r["path"]}')
            checked+=1
    if bad:raise SystemExit('\n'.join(bad))
    print(f'All {checked} data files verified')
if __name__=='__main__':main()
