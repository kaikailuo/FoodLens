"""Package the analysis, plots and reproducible source files, never training weights or data."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def codefiles():
    sources={p for glob in ['foodlens/**/*.py','foodlens/third_party/*.txt','configs/**/*.json',
                  'scripts/supp_*.*','tests/test_supp*.py','tests/test_hybrid_v2.py','tests/test_engineering.py',
                  'requirements*.txt','THIRD_PARTY.md','HYBRID_V2.md'] for p in Path().glob(glob)}
    sources.add(Path('scripts/check_visual_transfer.py'))
    todo=list(sources)
    while todo:
        p=todo.pop()
        if p.suffix!='.py':
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            deps=[]
            if isinstance(node,ast.ImportFrom) and node.module:
                deps=([node.module] if node.module!='scripts' else ['scripts.'+n.name for n in node.names])
            elif isinstance(node,ast.Import):
                deps=[n.name for n in node.names]
            for mod in deps:
                if mod.startswith('scripts.'):
                    dep=Path(mod.replace('.','/')+'.py')
                    if dep.is_file() and dep not in sources:
                        sources.add(dep)
                        todo.append(dep)
    return sorted(sources)


def included(p):
    if any(k in p.parts for k in ['server-only','__pycache__','.git','.env','.venv']):
        return False
    if p.name in {'CONTENTS.sha256','git-after.tmp'}:
        return False
    return p.suffix.lower() in {'.md','.html','.sha256','.csv','.json','.jsonl','.txt','.log',
                                 '.py','.sh','.png','.svg','.patch'}


def package(root,output):
    source_list=[]
    for p in codefiles():
        dst=root/'code'/p
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,dst)
        source_list.append(dict(file=p.as_posix(),sha256=sha(p),supplement=(
            p.name.startswith(('supp_','test_supp')) or p.name=='hybrid_b.py')))
    (root/'provenance/sources.json').write_text(json.dumps(source_list,indent=2),encoding='utf8')
    files={p.relative_to(root):p for p in sorted(root.rglob('*')) if p.is_file() and included(p.relative_to(root))}
    for name in ['REPORT.md','DEFENSE_SUMMARY.md','README.md','REPORT.html','DEFENSE_SUMMARY.html',
                 'metrics/results.csv','transfer/audit.json','inventory/new_weights.csv',
                 'fresh_rgb/S3.jsonl','fresh_rgb/S4_123.jsonl','code/scripts/supp_metrics.py']:
        assert Path(name) in files,name
    for name in ['REPORT.md','DEFENSE_SUMMARY.md','README.md','inventory/COSTS.md','fusion/REPLAY.md']:
        src=root/name
        md=src.read_text(encoding='utf8')
        assert not re.search(r'__\w+_RESULT__|\{\{\w+\}\}',md)
        for link in re.findall(r'\]\(([^)]+)\)',md):
            if link.startswith(('https://','#','http://')):
                continue
            dest=(src.parent/link.split('#')[0]).resolve()
            assert dest.exists() and dest.is_relative_to(root.resolve()),(name,link)
            if dest.is_file():
                assert dest.relative_to(root.resolve()) in files,(name,link)
    meta=json.loads((root/'metrics/protocol.json').read_text(encoding='utf8'))
    assert len(meta['candidates'])==170
    for arm,entry in meta['candidates'].items():
        assert not entry['missing_ids'] and entry.get('text'),arm
        for key in ['path','text']:
            assert Path(entry[key]) in files
        assert sha(root/entry['path'])==entry['sha256']
    data=''.join(f'{sha(p)}  {key.as_posix()}\n' for key,p in files.items())
    (root/'CONTENTS.sha256').write_text(data,encoding='utf8')
    files[Path('CONTENTS.sha256')]=root/'CONTENTS.sha256'
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for key,p in files.items():
            assert p.stat().st_size<8*1024**2,(p,p.stat().st_size)
            z.write(p,root.name+'/'+key.as_posix())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)
        for line in data.splitlines():
            expected,name=line.split('  ',1)
            assert hashlib.sha256(z.read(root.name+'/'+name)).hexdigest()==expected,name
    tmp.replace(output)
    fingerprint=sha(output)
    output.with_suffix('.zip.sha256').write_text(f'{fingerprint}  {output.name}\n',encoding='utf8')
    print(output.resolve(),len(files),output.stat().st_size,fingerprint,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('zip',type=Path)
    a=p.parse_args()
    package(a.root,a.zip)
