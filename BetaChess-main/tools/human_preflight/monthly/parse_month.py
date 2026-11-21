import io
import json
import re
import sys
import time
from pathlib import Path

import chess.pgn
import compression.zstd as z

MONTH = sys.argv[1] if len(sys.argv) > 1 else '2026-10'
ROOT = Path('datasets/human_antichess_preflight/monthly') / MONTH
SRC = ROOT / f'lichess_db_antichess_rated_{MONTH}.pgn.zst'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'games_meta.jsonl'
def speed(i,c):
    e=i+40*c
    return 'ultra' if e<=29 else 'bullet' if e<=179 else 'blitz' if e<=479 else 'rapid' if e<=1499 else 'classical'
def elo(h,c):
    try: return int(h.get(f'{c}Elo',''))
    except: return None
t0=time.time(); n=0; bad=0; first=[]; last=[]; prev=None; nonmono=0
with z.ZstdFile(SRC,'rb') as raw, io.TextIOWrapper(raw,encoding='utf-8',errors='replace') as f, OUT.open('w') as out:
    while True:
        try:
            g=chess.pgn.read_game(f)
        except Exception:
            bad+=1; continue
        if g is None: break
        h=g.headers
        gidm=re.search(r'/([A-Za-z0-9]{8})$',h.get('Site',''))
        gid=gidm.group(1) if gidm else ''
        utc=(h.get('UTCDate','')+'T'+h.get('UTCTime','')).strip('T')
        if len(first)<5: first.append(utc)
        if len(last)>=5: last.pop(0)
        last.append(utc)
        if prev and utc<prev: nonmono+=1
        prev=utc
        m=re.fullmatch(r'(\d+)\+(\d+)',h.get('TimeControl',''))
        sp=speed(int(m.group(1)),int(m.group(2))) if m else 'invalid'
        plies=sum(1 for _ in g.mainline_moves())
        row={'gid':gid,'utc':utc,'w':h.get('White',''),'b':h.get('Black',''),
             'we':elo(h,'White'),'be':elo(h,'Black'),'tc':h.get('TimeControl',''),'sp':sp,
             'term':h.get('Termination',''),'var':h.get('Variant',''),'res':h.get('Result',''),
             'wt':h.get('WhiteTitle',''),'bt':h.get('BlackTitle',''),'plies':plies,
             'clock':('[%clk' in g.variations[0].comment if g.variations else False)}
        out.write(json.dumps(row,separators=(',',':'))+'\n')
        n+=1
        if n%50000==0: print('games',n,'sec',round(time.time()-t0,1),flush=True)
print('done games',n,'bad',bad,'nonmono',nonmono,'sec',round(time.time()-t0,1))
print('first',first,'last',last)
