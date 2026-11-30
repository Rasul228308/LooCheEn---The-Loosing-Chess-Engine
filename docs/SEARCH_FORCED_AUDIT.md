# SEARCH_FORCED AUDIT

## A0: git log and diff

```
git log --oneline -6
git diff --stat HEAD~1
```
Patch saved to /tmp/search_diff.patch.

## A1: Flag definitions

- **forced_chain**: Defined in `native_core/src/search.rs:48` as `pub forced_chain: bool` in `SearchParams`. Default: `false` (off). When on, nodes with exactly one legal move are walked without an NN eval until a terminal or branching node is reached.

- **mcts_solver**: Defined in `native_core/src/search.rs:50` as `pub mcts_solver: bool` in `SearchParams`. Default: `false` (off). When on, MCTS-solver style proven win/loss propagation is enabled.

- **Independence**: 
  - `mcts_solver` alone establishes `proven` values on nodes (win/loss propagation) but does NOT avoid the forced-root shortcut — that requires `forced_root_fast_path`.
  - `forced_chain` alone walks forced nodes without NN eval but does NOT create proven values.
  - They are **independent**: `forced_chain` affects the select_leaf walk; `mcts_solver` affects proven propagation and best_visited_move preference. Either flag alone does not combine both behaviors.

- **Python exposure**: Both are exposed to Python via `SearchParams::from_dict()` at `native_core/src/search.rs:106-107`, which reads them from a dict with default `false`. However, they are NOT currently included in the MCTS params dict returned by `_mcts_params()` in `search/common.py`, so they must be passed explicitly when constructing `SearchParams` from Python.

## A2: Terminal values

| Condition | Value (side to move) | Quote |
|---|---|---|
| (a) No pieces left | `Some(1.0)` if side to move has no pieces | `if board.side_empty(board.turn) { return Some(1.0); }` |
| (b) Pieces but no legal moves (stalemate) | `Some(0.0)` | `if movegen::legal_moves(board).is_empty() { return Some(0.0); }` |
| (c) Threefold repetition | `Some(0.0)` | `if is_repetition(board, 5) { return Some(0.0); }` |
| (d) Fullmove cap (75-move rule) | `Some(0.0)` | `if board.halfmove >= 150 { return Some(0.0); }` |

## A3: Sign table

| Concept | Meaning |
|---|---|
| `node.proven = Some(+1.0)` | This node is a **proven win** for the side to move |
| `node.proven = Some(-1.0)` | This node is a **proven loss** for the side to move |
| `node.proven = Some(+1.0)` from child | `Some(-1.0)` child (child loses) → parent wins → `Some(1.0)` |
| `node.proven = Some(-1.0)` from child | `Some(+1.0)` child (child wins) → parent loses → `Some(-1.0)` |
| `node.proven = Some(0.0)` (draw) | **Ignored** — draws are not proven; child with `proven_val == 0.0` is skipped in `update_proven` |
| `node.proven = None` | Unproven — if not all children have proven status, node stays `None` |

**`update_proven` logic** (search.rs:804-844):
- Any child with `proven_val < 0` → `child_proven_win_count += 1` (from child's STM: child loses, so from parent's STM after negation: parent wins)
- Any child with `proven_val > 0` → `child_proven_loss_count += 1` (from child's STM: child wins, so from parent's STM after negation: parent loses)
- `proven_val == 0.0` (draw): ignored, does NOT count toward proven determination
- If `any_child_proven_win` → node proven = `Some(1.0)`
- Else if `all_children_proven_losses` (all counted children have `proven_val > 0`) → node proven = `Some(-1.0)`
- Otherwise → node proven = `None`

## A4: Can a draw ever be marked proven?

**No**. The guard at `search.rs:828-830` explicitly excludes draws:
```rust
let all_children_proven_losses = total_counted > 0
    && child_proven_loss_count == total_counted;
```
And draws (`proven_val == 0.0`) are skipped at line 823: `// proven_val == 0.0 (draw): ignored, do NOT prove draws`. Since a draw child does not count, and not all children need be counted, a position with any draw child cannot be proven loss. Thus a draw can never be marked proven — it is impossible.

## A5: Forced-chain walk

| Aspect | Description |
|---|---|
| **Chain nodes created in tree?** | Yes. When `forced_chain` is on and a node has exactly one legal action, `select_leaf` walks to that child without evaluation (line 735-747). The child node is already in the tree (created during expansion) and is simply traversed through. |
| **Their prior?** | The child's prior is whatever was set during expansion (clamped and normalized). When walking through a chain, the prior is not recomputed — the existing prior is used. |
| **Visit count/value updated in backup with correct sign per ply?** | Yes. `backup()` at line 773-786 negates the value per ply (`value = -value`), correctly propagating the sign across the chain. |
| **What stops the walk?** | The loop in `select_leaf` (line 721-771) stops when: (1) the current node is not `is_expanded`, (2) `terminal.is_some()`. Additionally, the `forced_chain` condition at line 735 only triggers when `self.nodes[current].action_idxes.len() == 1`, so if there are >=2 legal moves, the walk stops and normal MCTS selection resumes. |
| **MAX chain-length cap?** | No explicit cap in the code. The walk naturally terminates when a terminal or branching node is reached. **If no cap is desired, add one**: at the cap (e.g. 64), stop and use an NN eval at that node to prevent infinite loops on repeating forced moves. |

## A6: Single-legal-move root

**What `run()` returns**:
- **visits vector**: One-hot at the only action (since there's only one legal move, the visit is concentrated on that action).
- **root value**: Must be finite, not NaN. Obtained from the backed-up value through the single child.
- **best move**: The sole legal action.
- **status**: Can be `"search_skipped_forced_root"` when `forced_chain` is on and root has one legal move.

**`reads_on_reused_root` increment** (line 1128-1130):
- When `single_legal_root && self.params.forced_chain`, the code increments `reads_on_reused_root += 1`.
- **Issue**: A forced root must NOT count as reads on a reused root, because the subtree is structurally extended via `expand_forced_root` and the "read" is not a normal re-use of an existing subtree — it's a special-case fast path. The counter should either not be incremented, or the condition should be revised to only count when the root was already in the tree from a previous move (subtree reuse), not when forced_root_fast_path or forced_chain creates a new structural extension.

## A7: NN cache (eval_key)

From `native_core/src/board.rs:282-283`:
```rust
pub fn eval_key(&self) -> u64 {
    self.key() ^ zobrist_halfmove(self.halfmove) ^ zobrist_ep_raw(self.ep)
}
```

**Fields in eval_key**:
1. **Repetition key** (`key()`): Board position + side to move + castling rights + **raw en passant square** (for repetition tracking, does NOT include the ep contribution for TT keying).
2. **Halfmove clock** (`zobrist_halfmove(self.halfmove)`): 50-move / 75-move rule tracking.
3. **Raw en passant** (`zobrist_ep_raw(self.ep)`): The ep square state — distinct from the ep in `key()`.

**Does eval_key include everything the network input depends on?**
The network input (via `encode_board`) depends on:
- 16 piece planes (both colors, piece types)
- Side to move
- En passant square
- Halfmove clock
- **History planes** (if enabled — the history is tracked via `key_history` and used in `position_compatible` for subtree reuse, but is NOT part of `eval_key()` itself)

**Hit/miss counters exported to Python**: 
From `search.rs` timer/outputs (search.rs:1217-1222):
- `inference_count`: number of NN calls
- `tt_hits`: TT hits (q hits)
- `tt_policy_hits`: policy TT hits

These are accessible via `handle.last_timings` in Python.

## A8: Tests added (Phase A only, read-only audit)

**NONE** — this is a read-only audit phase; no new tests are being added in Phase A.