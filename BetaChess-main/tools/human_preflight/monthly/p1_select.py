#!/usr/bin/env python3
# Numerical choices: see BetaChess-main/docs/NUMERICAL_DECISIONS.md.
"""Select one monthly human game pool (P1 selector).

The default month and flag settings reproduce P1 2026-10 exactly.
The `--exclude-human-vs-bot` flag is proposed for new months (D14).
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

try:
    from .account_norm import account_in, normalize_accounts
except ImportError:  # direct script execution
    from account_norm import account_in, normalize_accounts

ROOT = Path('/home/youpiter/work/betachess/BetaChess-main/datasets/human_antichess_preflight')
DEFAULT_MONTH = '2026-10'
SEL = 'dump-select-v1-20261120'
SPLIT = 'monthly-p1-game-split-v1-20261120'
ACC = 'heldout-account-v2-20261120'
TARGETS = {'1500-1999': 50000, '2000-2199': 36293, '2200+': 13707}


def whash(gid):
    return int.from_bytes(hashlib.sha256((SEL + ':' + gid).encode()).digest()[:8], 'big')


def bucket(a):
    return int(hashlib.sha256((ACC + ':' + a.casefold()).encode()).hexdigest()[:8], 16) % 20 == 0


def band(r):
    return '1500-1999' if r < 2000 else '2000-2199' if r < 2200 else '2200+'


def game_split(gid):
    return (
        'train'
        if int(hashlib.sha256((SPLIT + ':' + gid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.85
        else 'validation'
    )


def _is_bot(g):
    return g['wt'].upper() == 'BOT' or g['bt'].upper() == 'BOT'


def select_games(
    games,
    month=DEFAULT_MONTH,
    *,
    exclude_human_vs_bot=False,
    train_only=False,
    exclude_gids=(),
    api_ids=(),
    api_accounts=(),
    targets=None,
    legacy_exact_accounts=False,
):
    """Return (summary, selected, hvb_manifest) without writing files."""
    targets = TARGETS if targets is None else targets
    exclude_gids = set(exclude_gids)
    api_ids = set(api_ids)
    api_accounts = normalize_accounts(api_accounts, legacy_exact=legacy_exact_accounts)
    counts = collections.Counter()
    speeds = collections.Counter()
    results = collections.Counter()
    term_band = collections.defaultdict(collections.Counter)
    result_band = collections.defaultdict(collections.Counter)
    accepted = []
    for g in games:
        we, be = g['we'], g['be']
        avg = (we + be) / 2 if we is not None and be is not None else None
        wbot = g['wt'].upper() == 'BOT'
        bbot = g['bt'].upper() == 'BOT'
        counts['total'] += 1
        speeds[g['sp']] += 1
        if g['var'] != 'Antichess':
            counts['variant'] += 1
            continue
        if g['sp'] not in ('bullet', 'blitz'):
            counts['speed_excluded'] += 1
            counts['speed_' + g['sp']] += 1
            continue
        if avg is None:
            counts['missing_rating'] += 1
            continue
        if avg < 1500:
            counts['rating_below_1500'] += 1
            continue
        if g['term'] == 'Abandoned':
            counts['abandoned'] += 1
            continue
        if wbot and bbot:
            counts['bot_vs_bot'] += 1
            continue
        if g['res'] not in ('1-0', '0-1', '1/2-1/2'):
            counts['unusable_result'] += 1
            continue
        if wbot or bbot:
            counts['human_vs_bot'] += 1
        accepted.append(g)

    # recompute exclusive waterfall consistent with admission
    wf = collections.Counter()
    for g in games:
        we, be = g['we'], g['be']
        avg = (we + be) / 2 if we is not None and be is not None else None
        wbot = g['wt'].upper() == 'BOT'
        bbot = g['bt'].upper() == 'BOT'
        if g['var'] != 'Antichess':
            k = 'variant'
        elif g['sp'] not in ('bullet', 'blitz'):
            k = 'speed_excluded'
        elif avg is None:
            k = 'missing_rating'
        elif avg < 1500:
            k = 'rating_below_1500'
        elif g['term'] == 'Abandoned':
            k = 'abandoned'
        elif wbot and bbot:
            k = 'bot_vs_bot'
        elif g['res'] not in ('1-0', '0-1', '1/2-1/2'):
            k = 'unusable_result'
        else:
            k = 'accepted'
        wf[k] += 1
        if k == 'accepted':
            b = band(avg)
            results[g['res']] += 1
            result_band[b][g['res']] += 1
            term_band[b][g['term']] += 1

    eligible = []
    hvb_manifest = []
    api_excluded = 0
    p1_dedupe_excluded = 0
    for g in accepted:
        if (
            g['gid'] in api_ids
            or account_in(g['w'], api_accounts, legacy_exact=legacy_exact_accounts)
            or account_in(g['b'], api_accounts, legacy_exact=legacy_exact_accounts)
        ):
            api_excluded += 1
            continue
        if g['gid'] in exclude_gids:
            p1_dedupe_excluded += 1
            continue
        if _is_bot(g):
            hvb_manifest.append(
                {
                    'gid': g['gid'],
                    'white': g['w'],
                    'black': g['b'],
                    'white_title': g['wt'],
                    'black_title': g['bt'],
                    'band': band((g['we'] + g['be']) / 2),
                    'speed': g['sp'],
                    'result': g['res'],
                }
            )
            if exclude_human_vs_bot:
                continue
        eligible.append(g)

    by = collections.defaultdict(list)
    for g in eligible:
        by[band((g['we'] + g['be']) / 2)].append(g)
    selected = []
    actual = {}
    for b, t in targets.items():
        pool = sorted(by[b], key=lambda g: whash(g['gid']))
        take = min(t, len(pool))
        actual[b] = take
        selected.extend(pool[:take])
    selected.sort(key=lambda g: whash(g['gid']))
    heldout_dropped = 0
    if train_only:
        kept = []
        for g in selected:
            if bucket(g['w']) or bucket(g['b']):
                heldout_dropped += 1
                continue
            kept.append(g)
        selected = kept

    classes = collections.Counter()
    split_counts = collections.Counter()
    accs = set()
    hvb = 0
    bands = collections.Counter()
    speeds_sel = collections.Counter()
    sel_out = []
    for g in selected:
        wh, bh = bucket(g['w']), bucket(g['b'])
        if wh and bh:
            cls = 'V2_both'
        elif wh or bh:
            cls = 'V1_one'
        else:
            cls = 'T_train'
        classes[cls] += 1
        if _is_bot(g):
            hvb += 1
        b = band((g['we'] + g['be']) / 2)
        bands[b] += 1
        speeds_sel[g['sp']] += 1
        gs = ('train' if train_only else game_split(g['gid'])) if cls == 'T_train' else None
        split_counts[(cls, gs or 'eval')] += 1
        accs.update((g['w'], g['b']))
        sel_out.append(
            {
                'gid': g['gid'],
                'class': cls,
                'game_split': gs,
                'band': b,
                'speed': g['sp'],
                'human_vs_bot': _is_bot(g),
            }
        )

    summary = {
        'month': month,
        'total_games': len(games),
        'admission': (
            'Antichess; bullet/blitz; ratings present; average>=1500; '
            'termination!=Abandoned; not bot-vs-bot; result in 1-0/0-1/1/2'
        ),
        'waterfall': dict(wf),
        'waterfall_pct': {k: v / len(games) for k, v in wf.items()},
        'speed_counts_all': dict(speeds),
        'speed_excluded_split': {
            'ultrabullet': counts['speed_ultra'],
            'rapid': counts['speed_rapid'],
            'classical': counts['speed_classical'],
        },
        'accepted': len(accepted),
        'accepted_human_vs_bot': counts['human_vs_bot'],
        'results': dict(results),
        'result_band': {b: dict(result_band[b]) for b in ('1500-1999', '2000-2199', '2200+')},
        'termination_band': {b: dict(term_band[b]) for b in ('1500-1999', '2000-2199', '2200+')},
        'api_excluded': api_excluded,
        'p1_dedupe_excluded': p1_dedupe_excluded,
        'legacy_exact_accounts': bool(legacy_exact_accounts),
        'exclude_human_vs_bot': bool(exclude_human_vs_bot),
        'hvb_excluded_from_pool': len(hvb_manifest) if exclude_human_vs_bot else 0,
        'train_only': bool(train_only),
        'heldout_dropped_after_cap': heldout_dropped,
        'eligible': len(eligible),
        'eligible_band': {b: len(by[b]) for b in targets},
        'selected': len(selected),
        'selected_band': actual,
        'selected_speed': dict(speeds_sel),
        'selected_human_vs_bot': hvb,
        'classes': dict(classes),
        'split_counts': {f'{k[0]}:{k[1]}': v for k, v in split_counts.items()},
        'distinct_accounts': len(accs),
    }
    return summary, sel_out, hvb_manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--month', default=DEFAULT_MONTH)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--exclude-human-vs-bot', action='store_true')
    ap.add_argument('--train-only', action='store_true')
    ap.add_argument(
        '--legacy-exact-accounts',
        action='store_true',
        help='reproduce the historical exact-case account rule (audits only; default is casefold)',
    )
    ap.add_argument('--exclude-gids-from', type=Path, default=None)
    args = ap.parse_args(argv)

    month_dir = ROOT / 'monthly' / args.month
    out = (args.out or ROOT / 'prepared' / f'monthly_p1_{args.month}_optionB').expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with open(ROOT / 'prepared/human-antichess-prefight-v2-20261102.prepare_report.json') as f:
        rep = json.load(f)
    api_ids = set(rep['train_game_ids']) | set(rep['validation_game_ids'])
    with open(ROOT / 'raw/acquisition_meta.json') as f:
        api_accounts = {a['id'] for a in json.load(f)['accounts']}
    exclude_gids = set()
    if args.exclude_gids_from is not None:
        prior = json.loads(args.exclude_gids_from.read_text())
        exclude_gids = {g['gid'] for g in prior['games']}

    with open(month_dir / 'games_meta.jsonl') as f:
        games = [json.loads(line) for line in f]
    if args.month == DEFAULT_MONTH:
        assert len(games) == 419316, len(games)

    summary, sel_out, hvb_manifest = select_games(
        games,
        args.month,
        exclude_human_vs_bot=args.exclude_human_vs_bot,
        train_only=args.train_only,
        exclude_gids=exclude_gids,
        api_ids=api_ids,
        api_accounts=api_accounts,
        legacy_exact_accounts=args.legacy_exact_accounts,
    )
    version = f'monthly-p1-{args.month}-optionB-v1'
    selection = {'version': version, 'salt': SEL, **summary, 'games': sel_out}
    (out / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    (out / 'selection_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'excluded_human_vs_bot.json').write_text(
        json.dumps(
            {
                'version': version,
                'month': args.month,
                'salt': SEL,
                'flag': 'exclude_human_vs_bot',
                'default': False,
                'flag_on': bool(args.exclude_human_vs_bot),
                'count': len(hvb_manifest),
                'excluded_from_pool': len(hvb_manifest) if args.exclude_human_vs_bot else 0,
                'games': hvb_manifest,
            },
            indent=2,
        )
        + '\n'
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
