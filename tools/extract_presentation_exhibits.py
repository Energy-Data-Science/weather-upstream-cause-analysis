"""Inspect selected source slides without modifying or redistributing the full deck."""
from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,json,posixpath,xml.etree.ElementTree as ET
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('deck',type=Path);p.add_argument('--output',type=Path,default=Path('.build/deck_exhibits'));args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);rows=[]
    with ZipFile(args.deck) as z:
        for n in list(range(110,114))+list(range(123,129)):
            root=ET.fromstring(z.read(f'ppt/slides/slide{n}.xml'))
            rels={r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read(f'ppt/slides/_rels/slide{n}.xml.rels'))}
            row=dict(slide=n,text=[t.text or '' for t in root.findall('.//a:t',NS)],images=[])
            for i,node in enumerate(root.findall('.//p:pic',NS)):
                blip=node.find('.//a:blip',NS)
                if blip is None:continue
                rid=blip.attrib.get('{'+NS['r']+'}embed')
                if not rid:continue
                path=posixpath.normpath(posixpath.join('ppt/slides',rels[rid]));data=z.read(path)
                name=f'slide_{n}_image_{i+1}{Path(path).suffix}';(args.output/name).write_bytes(data)
                row['images'].append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
            rows.append(row)
    (args.output/'source.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(args.deck.read_bytes()).hexdigest(),slides=rows),indent=2))
if __name__=='__main__':main()
