import collections
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight')
M=ROOT/'monthly/2026-10'
OUT=ROOT/'prepared/monthly_p1_2026-10_optionB'
OUT.mkdir(parents=True, exist_ok=True)
rep=json.load(open(ROOT/'prepared/human-antichess-prefight-v2-20261102.prepare_report.json'))
api_ids=set(rep['train_game_ids'])|set(rep['validation_game_ids'])
api_accounts={a['id'] for a in json.load(open(ROOT/'raw/acquisition_meta.json'))['accounts']}
SEL='dump-select-v1-20261120'; SPLIT='monthly-p1-game-split-v1-20261120'; ACC='heldout-account-v2-20261120'

def whash(gid): return int.from_bytes(hashlib.sha256((SEL+':'+gid).encode()).digest()[:8],'big')
def bucket(a): return int(hashlib.sha256((ACC+':'+a.casefold()).encode()).hexdigest()[:8],16)%20==0
def band(r):
    return '1500-1999' if r<2000 else '2000-2199' if r<2200 else '2200+'
def game_split(gid): return 'train' if int(hashlib.sha256((SPLIT+':'+gid).encode()).hexdigest()[:8],16)/0xffffffff < 0.85 else 'validation'

games=[]
for line in open(M/'games_meta.jsonl'):
    games.append(json.loads(line))
assert len(games)==419316, len(games)
counts=collections.Counter(); speeds=collections.Counter(); results=collections.Counter()
term_band=collections.defaultdict(collections.Counter); result_band=collections.defaultdict(collections.Counter)
accepted=[]
for g in games:
    we,be=g['we'],g['be']; avg=(we+be)/2 if we is not None and be is not None else None
    wbot=g['wt'].upper()=='BOT'; bbot=g['bt'].upper()=='BOT'
    counts['total']+=1
    speeds[g['sp']]+=1
    if g['var']!='Antichess': counts['variant']+=1; continue
    if g['sp'] not in ('bullet','blitz'):
        counts['speed_excluded']+=1
        counts['speed_'+g['sp']]+=1
        continue
    if avg is None: counts['missing_rating']+=1; continue
    if avg<1500: counts['rating_below_1500']+=1; continue
    if g['term']=='Abandoned': counts['abandoned']+=1; continue
    if wbot and bbot: counts['bot_vs_bot']+=1; continue
    if g['res'] not in ('1-0','0-1','1/2-1/2'):
        counts['unusable_result']+=1; continue
    if wbot or bbot: counts['human_vs_bot']+=1
    accepted.append(g)

# recompute exclusive waterfall consistent with admission
wf=collections.Counter()
for g in games:
    we,be=g['we'],g['be']; avg=(we+be)/2 if we is not None and be is not None else None
    wbot=g['wt'].upper()=='BOT'; bbot=g['bt'].upper()=='BOT'
    if g['var']!='Antichess': k='variant'
    elif g['sp'] not in ('bullet','blitz'): k='speed_excluded'
    elif avg is None: k='missing_rating'
    elif avg<1500: k='rating_below_1500'
    elif g['term']=='Abandoned': k='abandoned'
    elif wbot and bbot: k='bot_vs_bot'
    elif g['res'] not in ('1-0','0-1','1/2-1/2'): k='unusable_result'
    else: k='accepted'
    wf[k]+=1
    if k=='accepted':
        b=band(avg)
        results[g['res']]+=1
        result_band[b][g['res']]+=1
        term_band[b][g['term']]+=1

eligible=[]
for g in accepted:
    if g['gid'] in api_ids or g['w'] in api_accounts or g['b'] in api_accounts: continue
    eligible.append(g)

targets={'1500-1999':50000,'2000-2199':36293,'2200+':13707}
by=collections.defaultdict(list)
for g in eligible:
    by[band((g['we']+g['be'])/2)].append(g)
selected=[]; actual={}
for b,t in targets.items():
    pool=sorted(by[b],key=lambda g:whash(g['gid']))
    take=min(t,len(pool)); actual[b]=take
    selected.extend(pool[:take])
selected.sort(key=lambda g:whash(g['gid']))

classes=collections.Counter(); split_counts=collections.Counter(); accs=set(); hvb=0; bands=collections.Counter(); speeds_sel=collections.Counter()
sel_out=[]
for g in selected:
    wh,bh=bucket(g['w']),bucket(g['b'])
    if wh and bh: cls='V2_both'
    elif wh or bh: cls='V1_one'
    else: cls='T_train'
    classes[cls]+=1
    if g['wt'].upper()=='BOT' or g['bt'].upper()=='BOT': hvb+=1
    b=band((g['we']+g['be'])/2); bands[b]+=1; speeds_sel[g['sp']]+=1
    gs=game_split(g['gid']) if cls=='T_train' else None
    split_counts[(cls,gs or 'eval')]+=1
    accs.update((g['w'],g['b']))
    sel_out.append({'gid':g['gid'],'class':cls,'game_split':gs,'band':b,'speed':g['sp'],'human_vs_bot':g['wt'].upper()=='BOT' or g['bt'].upper()=='BOT'})

summary={
 'month':'2026-10','total_games':len(games),'admission':'Antichess; bullet/blitz; ratings present; average>=1500; termination!=Abandoned; not bot-vs-bot; result in 1-0/0-1/1/2',
 'waterfall':dict(wf),'waterfall_pct':{k:v/len(games) for k,v in wf.items()},
 'speed_counts_all':dict(speeds),'speed_excluded_split':{'ultrabullet':counts['speed_ultra'],'rapid':counts['speed_rapid'],'classical':counts['speed_classical']},
 'accepted':len(accepted),'accepted_human_vs_bot':counts['human_vs_bot'],
 'results':dict(results),'result_band':{b:dict(result_band[b]) for b in ('1500-1999','2000-2199','2200+')},
 'termination_band':{b:dict(term_band[b]) for b in ('1500-1999','2000-2199','2200+')},
 'api_excluded':len(accepted)-len(eligible),'eligible':len(eligible),'eligible_band':{b:len(by[b]) for b in targets},
 'selected':len(selected),'selected_band':actual,'selected_speed':dict(speeds_sel),'selected_human_vs_bot':hvb,
 'classes':dict(classes),'split_counts':{f'{k[0]}:{k[1]}':v for k,v in split_counts.items()},
 'distinct_accounts':len(accs),
}
(OUT/'selection.json').write_text(json.dumps({'version':'monthly-p1-2026-10-optionB-v1','salt':SEL,**summary,'games':sel_out},indent=2)+'\n')
(OUT/'selection_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
