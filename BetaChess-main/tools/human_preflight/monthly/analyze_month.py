import collections
import hashlib
import json
from pathlib import Path

ROOT=Path('datasets/human_antichess_preflight')
M=ROOT/'monthly/2026-10'
rep=json.load(open(ROOT/'prepared/human-antichess-prefight-v2-20261102.prepare_report.json'))
api=set(rep['train_game_ids'])|set(rep['validation_game_ids'])
meta=json.load(open(ROOT/'raw/acquisition_meta.json'))['accounts']
api_accounts={a['id'] for a in meta}
SALT='heldout-account-v2-20261120'
def bucket(a): return int(hashlib.sha256((SALT+':'+a.casefold()).encode()).hexdigest()[:8],16)%20==0
def w_hash(gid): return int.from_bytes(hashlib.sha256(('dump-select-v1-20261120:'+gid).encode()).digest()[:8],'big')
def band(r):
    if r is None: return 'missing'
    return '<1500' if r<1500 else '1500-1999' if r<2000 else '2000-2199' if r<2020 else '2200+' if False else ('2000-2199' if r<2200 else '2200+')
def game_band(e):
    if e is None: return 'missing'
    return '1500-1999' if e<2000 else '2000-2199' if e<2200 else '2200+'
def rf(r): return 0.25 if r<1500 else 0.50 if r<2000 else 0.75 if r<2200 else 1.0
def lf(plies):
    fm=plies//2
    return 0.40 if fm<25 else 1.10 if fm<50 else 1.00
games=[]; term=collections.Counter(); unusual=[]; ids=collections.Counter()
for line in open(M/'games_meta.jsonl'):
    g=json.loads(line); games.append(g); ids[g['gid']]+=1; term[g['term']]+=1
    if g['term'] not in ('Normal','Time forfeit','Abandoned'): unusual.append(g)
n=len(games)
# waterfall
wf=collections.Counter(); reasons=collections.Counter(); reasons_multi=collections.Counter()
for g in games:
    we,be=g['we'],g['be']; avg=(we+be)/2 if we is not None and be is not None else None
    wbot=g['wt'].upper()=='BOT'; bbot=g['bt'].upper()=='BOT'
    rs=[]
    if g['var']!='Antichess': rs.append('variant')
    if g['sp']=='invalid': rs.append('invalid_tc')
    elif g['sp'] in ('ultra','rapid','classical'): rs.append('speed_excluded')
    if avg is None: rs.append('missing_rating')
    elif avg<1500: rs.append('rating_below_1500')
    if g['term']=='Abandoned': rs.append('abandoned')
    if wbot and bbot: rs.append('bot_vs_bot')
    elif wbot or bbot: rs.append('human_vs_bot')
    for r in rs: reasons_multi[r]+=1
    if g['var']!='Antichess': k='variant'
    elif g['sp']=='invalid': k='invalid_tc'
    elif g['sp'] in ('ultra','rapid','classical'): k='speed_excluded'
    elif avg is None: k='missing_rating'
    elif avg<1500: k='rating_below_1500'
    elif g['term']=='Abandoned': k='abandoned'
    elif wbot and bbot: k='bot_vs_bot'
    elif wbot or bbot: k='human_vs_bot'
    else: k='accepted'
    wf[k]+=1; reasons[k]+=1
# ordering / slice comparison
def stats(rows):
    tot=len(rows); acc=0; bands=collections.Counter(); sp=collections.Counter()
    for g in rows:
        avg=(g['we']+g['be'])/2 if g['we'] is not None and g['be'] is not None else None
        if avg is not None: bands[game_band(avg)]+=1
        sp[g['sp']]+=1
        wbot=g['wt'].upper()=='BOT'; bbot=g['bt'].upper()=='BOT'
        if avg is not None and avg>=1500 and g['sp'] in ('bullet','blitz') and not wbot and not bbot: acc+=1
    return {'games':tot,'admitted':acc,'rate':acc/tot,'bands':dict(bands),'band_pct':{k:v/tot for k,v in bands.items()},'speed':dict(sp)}
prefix=stats(games[:38565]); full=stats(games)
deciles=[]
for i in range(10):
    a=i*n//10; b=(i+1)*n//10; s=stats(games[a:b]); s['decile']=i+1; s['utc_start']=games[a]['utc']; s['utc_end']=games[b-1]['utc']; deciles.append(s)
# admitted + selection
admitted=[g for g in games if (g['we'] is not None and g['be'] is not None and (g['we']+g['be'])/2>=1500 and g['sp'] in ('bullet','blitz') and g['wt'].upper()!='BOT' and g['bt'].upper()!='BOT')]
for g in admitted:
    g['_h']=w_hash(g['gid']); g['_gb']=game_band((g['we']+g['be'])/2)
    g['_rows']=min(g['plies'],120); g['_wr']=(g['_rows']+1)//2; g['_br']=g['_rows']//2
    g['_lf']=lf(g['plies']); g['_sf']=0.70 if g['sp']=='bullet' else 1.0
    g['_rfw']=rf(g['we']); g['_rfb']=rf(g['be'])
    g['_wgt']=g['_wr']*g['_rfw']*g['_lf']*g['_sf']+g['_br']*g['_rfb']*g['_lf']*g['_sf']
    g['_lt']=(g['_wr'] if g['we']<1500 else 0)+(g['_br'] if g['be']<1500 else 0)

def summarize(sel,name,extra=None):
    rows=sum(g['_rows'] for g in sel); wgt=sum(g['_wgt'] for g in sel)
    mrows=collections.Counter(); mw=collections.Counter(); accs=set(); accs_lt=set(); gb=collections.Counter(); grows=collections.Counter()
    for g in sel:
        gb[g['_gb']]+=1; grows[g['_gb']]+=g['_rows']
        for bandname,wrows,r,wfac in (('w',g['_wr'],g['we'],g['_rfw']),('b',g['_br'],g['be'],g['_rfb'])):
            if wrows:
                b=band(r); mrows[b]+=wrows; mw[b]+=wrows*wfac*g['_lf']*g['_sf']
        for a in (g['w'],g['b']): accs.add(a)
        if g['we']<1500: accs_lt.add(g['w'])
        if g['be']<1500: accs_lt.add(g['b'])
    classes=collections.Counter()
    for g in sel:
        if g['w'] in api_accounts or g['b'] in api_accounts: classes['X_api']+=1
        else:
            wh,bh=bucket(g['w']),bucket(g['b'])
            classes['V2_both' if wh and bh else 'V1_one' if wh or bh else 'T_train']+=1
    out={'name':name,'games':len(sel),'rows':rows,'policy_weight':wgt,
         'game_band':{k:{'games':gb[k],'rows':grows[k]} for k in ('1500-1999','2000-2199','2200+')},
         'mover_band':{k:{'rows':mrows[k],'rows_share':mrows[k]/rows if rows else 0,'weight':mw[k],'weight_share':mw[k]/wgt if wgt else 0} for k in ('<1500','1500-1999','2000-2199','2200+')},
         'mover_rows_below_1500':sum(g['_lt'] for g in sel),'mover_rows_below_1500_share':sum(g['_lt'] for g in sel)/rows if rows else 0,
         'distinct_accounts':len(accs),'accounts_with_any_below_1500':len(accs_lt),'account_below_1500_share':len(accs_lt)/len(accs) if accs else 0,
         'split_classes':dict(classes)}
    if extra: out.update(extra)
    return out
CAP=100000
natural=sorted(admitted,key=lambda g:g['_h'])[:CAP]
targets={'1500-1999':50000,'2000-2199':30000,'2200+':20000}
strat=[]
for b,k in targets.items():
    strat.extend(sorted([g for g in admitted if g['_gb']==b],key=lambda g:g['_h'])[:k])
strat=sorted(strat,key=lambda g:g['_h'])
nat=summarize(natural,'natural_100k',{'seed':'20261120','hash':'sha256(dump-select-v1-20261120:<gid>) first 8 bytes','cap_games':CAP})
stra=summarize(strat,'stratified_100k',{'targets':targets})
# api overlap
mid=set(g['gid'] for g in games); dup_ids=sum(1 for k,v in ids.items() if v>1)
api_in_month=api & mid; month_in_api=mid & api
admitted_ids=set(g['gid'] for g in admitted)
out={
 'month':'2026-10','file_bytes':Path(M/'lichess_db_antichess_rated_2026-10.pgn.zst').stat().st_size,
 'games':n,'unique_ids':len(mid),'duplicate_gid_rows':dup_ids,
 'ordering':{'first_utc':games[0]['utc'],'last_utc':games[-1]['utc'],'prefix_38565':prefix,'full':full,
             'prefix_vs_full_rate_delta_pp':(prefix['rate']-full['rate'])*100,
             'prefix_band_pct':prefix['band_pct'],'full_band_pct':full['band_pct'],
             'deciles':deciles},
 'waterfall_exclusive':dict(wf),'waterfall_pct':{k:v/n for k,v in wf.items()},
 'reason_overlap':dict(reasons_multi),
 'terminations':dict(term),'unusual_termination_count':len(unusual),'unusual_terminations':unusual,
 'api_overlap':{'api_total':len(api),'month_unique':len(mid),'api_ids_found_in_month':len(api_in_month),'month_ids_in_api':len(month_in_api),'admitted_month_ids':len(admitted_ids),'admitted_ids_in_api':len(admitted_ids&api),'admitted_overlap_share':len(admitted_ids&api)/len(admitted_ids),'month_games_from_api_accounts':sum(1 for g in games if g['w'] in api_accounts or g['b'] in api_accounts)},
 'admitted_total':len(admitted),'options':{'natural':nat,'stratified':stra},
 'holdout_salt':SALT,
}
Path(ROOT/'reports/monthly_analysis_2026-10.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ('games','unique_ids','duplicate_gid_rows','waterfall_exclusive','reason_overlap','terminations','unusual_termination_count','api_overlap','admitted_total')},indent=2))
print('PREFIX',json.dumps(prefix,indent=2)); print('FULL',json.dumps(full,indent=2))
print('NAT',json.dumps(nat,indent=2)); print('STRAT',json.dumps(stra,indent=2))
print('DECILES',json.dumps([{k:d[k] for k in ('decile','utc_start','utc_end','games','rate','band_pct')} for d in deciles],indent=1))
