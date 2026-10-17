# Gate C verification plan (fresh disposable clone, DO NOT replace current repo/backups)

Prereqs: backups intact (F:/backup/git-mirror + bundle + workdir-required), original repo untouched.

Steps:
1. git clone --mirror F:/backup/git-mirror/beta-chess-history.git to temp mirror or clone from bundle
2. git filter-repo --path BetaChess-main/datasets --path BetaChess-main/model_data --path BetaChess-main/forensic_block3 --path generate_sf_data_rs/target --path analysis_review --invert-paths? Or better: remove those paths from history (filter-repo). But note: model_data contains weights; we need to preserve externally selected weights in the filtered tree - easiest: after filtering, copy the curated kept weights from backup/workdir-required into the filtered working tree (and/or re-add only specific files). Also docs/curated outputs must be preserved.
3. Record old->new commit mapping (filter-repo can emit maps). Save mapping.
4. Verify: working code/tests present; curated reports/PNG present; selected weights present (iter235,236,iter0,trained8,anchors); commit count drops significantly; no datasets/model_data large blobs remain in filtered .git.
5. Compare: file hashes of curated files match. Verify import/CLI/checkpoint loads work.
6. Do NOT force-push; do NOT replace C: project. Discard disposable clone after verification.

Keep original repo (C:\Users\Rassul J\Desktop\BetaChess-main) and all backups unchanged.
