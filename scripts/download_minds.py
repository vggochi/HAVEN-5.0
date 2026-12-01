"""Download only a balanced, labelled subset of MINDS-Libras. No video is bundled."""
from __future__ import annotations
import argparse, csv, collections, io, os, re, shutil, time, urllib.request
from pathlib import Path
from urllib.parse import quote

BASE = 'https://huggingface.co/datasets/ibmectech/minds-libras-raw/resolve/main/'
DEFAULT_CLASSES = ('Banheiro','Cinco','Filho','Vacina')

def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'HAVEN-TCC/5.0'}), timeout=90)

def download(url, path):
    if path.is_file() and path.stat().st_size > 100_000:
        return
    partial = path.with_suffix(path.suffix+'.part')
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with request(url) as response, partial.open('wb') as f:
                shutil.copyfileobj(response,f,1024*1024)
                expected = response.headers.get('Content-Length')
            if expected and partial.stat().st_size != int(expected):
                raise IOError('Download incompleto')
            if partial.stat().st_size < 100_000:
                raise IOError('Arquivo de vídeo inválido')
            partial.replace(path)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == 2: raise
            time.sleep(2*(attempt+1))

def select_rows(rows, classes, signers, repetitions):
    bins = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        name = row['video_id'].strip()
        if not re.fullmatch(r'[^/\\]+\.mp4',name,re.I): continue
        bins[row['class'].strip().casefold()][row['user_id'].strip()].append(row)
    labels = list(bins) if classes == ['all'] else [x.casefold() for x in classes]
    missing = [x for x in labels if x not in bins]
    if missing: raise ValueError('Classes não encontradas: '+', '.join(missing))
    shared = set.intersection(*(set(s for s, videos in bins[label].items() if len(videos)>=repetitions) for label in labels))
    if len(shared)<signers: raise ValueError(f'Só {len(shared)} sinalizantes comuns com {repetitions} repetições.')
    chosen = sorted(shared)[:signers]
    return [row for label in labels for signer in chosen for row in sorted(bins[label][signer],key=lambda r:r['video_id'])[:repetitions]]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset', default='datasets/minds-libras')
    p.add_argument('--classes', nargs='+', default=list(DEFAULT_CLASSES))
    p.add_argument('--signers', type=int, default=5)
    p.add_argument('--repetitions', type=int, default=2)
    p.add_argument('--accept-terms',action='store_true')
    args=p.parse_args()
    if args.signers<3 or args.repetitions<2: p.error('Use pelo menos 3 sinalizantes e 2 repetições.')
    if not args.accept_terms:
        print('Fonte: https://huggingface.co/datasets/ibmectech/minds-libras-raw')
        print('Confira as condições de uso da base original: https://minds.eng.ufmg.br/projects.php')
        print('A licença do espelho não está explícita. Use apenas se tiver autorização para a finalidade acadêmica.')
        if input('Confirmo a autorização e desejo baixar os vídeos? Digite SIM: ').strip().upper()!='SIM':
            raise SystemExit('Download não autorizado. Use os vídeos que você já possui.')
    root=Path(args.dataset); root.mkdir(parents=True,exist_ok=True)
    with request(BASE+'annotations.csv') as r: raw=r.read().decode('utf-8-sig')
    rows=list(csv.DictReader(io.StringIO(raw)))
    if not rows or not {'class','user_id','video_id'}.issubset(rows[0]): raise SystemExit('Formato de anotações mudou.')
    chosen=select_rows(rows,args.classes,args.signers,args.repetitions)
    print(f'{len(chosen)} vídeos selecionados; download pode ocupar alguns GB. Arquivos existentes serão reaproveitados.')
    # Full annotation file permits later training with other locally obtained videos.
    (root/'annotations.csv').write_text(raw,encoding='utf-8')
    for i,row in enumerate(chosen,1):
        name=row['video_id']; print(f'[{i}/{len(chosen)}] {name}',flush=True)
        download(BASE+'videos/'+quote(name),root/'videos'/name)
    print('Download concluído. Agora execute a extração e o treinamento.')

if __name__=='__main__': main()
