/**
 * Low-token orchestration guard (Workstream A).
 *
 * Enforces, at the controller boundary:
 *  - max active subagent/task dispatches per parent (default 3),
 *  - request/task deduplication by stable hash,
 *  - fork/retry cause logging.
 *
 * Safety: every hook is wrapped so a guard fault can never break a session.
 * Enforcement can be downgraded or disabled by environment:
 *   OPENCODE_ORCHESTRATION_GUARD = enforce (default) | log | off
 *
 * NOTE: this plugin only observes `task` tool dispatches. It does not change
 * repository runtime architecture.
 */
import { FanoutGuard, formatForkLog } from "../lib/orchestration_guard.js"

const MODE = (process.env.OPENCODE_ORCHESTRATION_GUARD || "enforce").toLowerCase()
const MAX_ACTIVE = Number(process.env.OPENCODE_MAX_ACTIVE_SUBAGENTS || 3)

export default async function orchestrationGuard({ client } = {}) {
  const guards = new Map() // parentId -> FanoutGuard
  const inflight = new Map() // callID -> { parentId, childId, key }

  const guardFor = (parentId) => {
    if (!guards.has(parentId)) guards.set(parentId, new FanoutGuard({ maxActive: MAX_ACTIVE }))
    return guards.get(parentId)
  }

  const log = (entry) => {
    const line = formatForkLog(entry)
    try {
      client?.app?.log?.({ body: { service: "orchestration-guard", level: "info", message: line } })
    } catch {
      /* logging must never throw */
    }
    // Also emit to stderr so it is captured even without a client.
    process.stderr.write(`${line}\n`)
  }

  return {
    "tool.execute.before": async (input, output) => {
      try {
        if (MODE === "off") return
        const tool = input?.tool ?? input?.name
        if (tool !== "task") return

        const args = output?.args ?? {}
        const parentId = input?.sessionID ?? input?.sessionId ?? "root"
        const childId = input?.callID ?? input?.callId
        const prompt = args.prompt ?? args.description ?? ""
        const subagentType = args.subagent_type ?? args.subagentType
        const g = guardFor(parentId)

        const decision = g.beforeTask({
          parentId, childId, subagentType, prompt,
          taskId: args.task_id ?? args.taskId,
          artifactVersion: args.artifact_version ?? args.artifactVersion,
          operation: args.operation ?? subagentType,
        })
        log(decision)

        if (decision.decision !== "allow" && MODE === "enforce") {
          const why =
            decision.decision === "block"
              ? `active subagents (${decision.active}) would exceed limit ${MAX_ACTIVE}`
              : "an identical request already exists (deduplicated)"
          throw new Error(`[orchestration-guard] blocked task dispatch: ${why}`)
        }
        if (decision.decision === "allow") {
          inflight.set(childId, { parentId, childId: decision.childId, key: decision.key })
        }
      } catch (err) {
        // Re-throw only our intentional blocks; never let an internal fault escape.
        if (err && String(err.message).includes("[orchestration-guard]")) throw err
      }
    },

    "tool.execute.after": async (input) => {
      try {
        const tool = input?.tool ?? input?.name
        if (tool !== "task") return
        const callID = input?.callID ?? input?.callId
        const rec = inflight.get(callID)
        if (!rec) return
        const g = guardFor(rec.parentId)
        g.afterTask({ parentId: rec.parentId, childId: rec.childId, key: rec.key, reusable: true })
        inflight.delete(callID)
      } catch {
        /* never throw from after-hook */
      }
    },
  }
}
