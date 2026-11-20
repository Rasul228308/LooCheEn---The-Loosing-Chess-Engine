#!/usr/bin/env python3
"""Check side-to-move WDL signs on all prepared human rows."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

DATA=Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight/prepared/human-antichess-prefight-v1-20261101.train.clean.jsonl.gz')
OUT=Path(__file__).resolve().parent/'out'/'wdl_sign_check.json'

def main():
    n=0; bad=[]; counts={-1:0,0:0,1:0}
    with gzip.open(DATA,'rt') as f:
        for line in f:
            d=json.loads(line); n+=1; counts[d['wdl_stm']]+=1
            side=d['side_to_move']; res=d['result']
            if res=='1-0': exp=1 if side=='white' else -1
            elif res=='0-1': exp=-1 if side=='white' else 1
            else: exp=0
            if d['wdl_stm']!=exp and len(bad)<5: bad.append((d['game_id'],d['ply'],side,res,d['wdl_stm'],exp))
            if d['wdl_stm']!=exp: raise SystemExit(f'WDL mismatch {d}')
    report={'status':'PASS','rows':n,'wdl_counts':{str(k):v for k,v in counts.items()},'examples':bad,'mapping':'side_to_move perspective: white + result 1-0 => +1; black + 0-1 => +1; no draws'}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
