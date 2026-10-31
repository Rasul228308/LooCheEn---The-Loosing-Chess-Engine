/**
 * Pure orchestration-guard logic for the low-token protocol.
 *
 * Deterministic, no I/O, no network, no LLM. Kept outside `.opencode/plugin/`
 * so that opencode's plugin auto-discovery does not try to load the test file.
 */
import { createHash } from "node:crypto"

export const DEFAULT_MAX_ACTIVE_SUBAGENTS = 3

export function promptHash(text) {
  return createHash("sha256").update(String(text ?? ""), "utf8").digest("hex")
}

export function dedupKey({ taskId, promptHash: ph, artifactVersion, operation }) {
  return createHash("sha256")
    .update([taskId ?? "", ph ?? "", artifactVersion ?? "", operation ?? ""].join("\u0000"), "utf8")
    .digest("hex")
}

export function formatForkLog(entry) {
  const parent = entry.parentId ?? "root"
  const child = entry.childId ?? "-"
  return (
    `[orchestration-guard] decision=${entry.decision} hash=${String(entry.hash).slice(0, 12)} ` +
    `parent=${parent} child=${child} subagent=${entry.subagentType ?? "-"} ` +
    `active=${entry.active} cause=${entry.cause ?? "-"}`
  )
}

export class FanoutGuard {
  constructor({ maxActive = DEFAULT_MAX_ACTIVE_SUBAGENTS } = {}) {
    this.maxActive = maxActive
    this.active = new Map() // parentId -> Map(childId -> meta)
    this.results = new Map() // dedupKey -> stored result
    this.log = []
    this._seq = 0
  }

  _bucket(parentId) {
    if (!this.active.has(parentId)) this.active.set(parentId, new Map())
    return this.active.get(parentId)
  }

  activeCount(parentId) {
    return this._bucket(parentId).size
  }

  /**
   * Decide whether a task/subagent dispatch may proceed.
   * Returns { decision: 'allow' | 'dedup' | 'block', ... }.
   */
  beforeTask({ parentId, childId, subagentType, prompt, taskId, artifactVersion, operation }) {
    const ph = promptHash(prompt)
    const key = dedupKey({ taskId, promptHash: ph, artifactVersion, operation })

    if (this.results.has(key)) {
      const entry = {
        decision: "dedup", hash: ph, parentId, childId, subagentType,
        active: this.activeCount(parentId), cause: "identical_request_reused",
      }
      this.log.push(entry)
      return { ...entry, result: this.results.get(key) }
    }

    if (this.activeCount(parentId) >= this.maxActive) {
      const entry = {
        decision: "block", hash: ph, parentId, childId, subagentType,
        active: this.activeCount(parentId), cause: "fanout_limit_exceeded",
      }
      this.log.push(entry)
      return { ...entry }
    }

    const resolvedChild = childId ?? `${parentId}:${ph.slice(0, 8)}:${this._seq++}`
    this._bucket(parentId).set(resolvedChild, {
      subagentType, hash: ph, key,
    })
    const entry = {
      decision: "allow", hash: ph, parentId, childId: resolvedChild, subagentType,
      active: this.activeCount(parentId), cause: "within_budget",
    }
    this.log.push(entry)
    return { ...entry, key }
  }

  /** Record completion (and optionally a reusable result) for a dispatch. */
  afterTask({ parentId, childId, key, result, reusable = false }) {
    const bucket = this._bucket(parentId)
    bucket.delete(childId)
    if (reusable && key != null) this.results.set(key, result ?? null)
  }
}
