/**
 * Low-token orchestration guard — OpenCode V2 port.
 *
 * V1 -> V2 differences handled here:
 *  - entrypoint is Plugin.define({ id, setup(ctx) }) instead of a function
 *    returning a hook map.
 *  - hooks register on their domain: ctx.tool.hook("execute.before" | "execute.after").
 *  - the delegation tool is `subagent` (V1 called it `task`); both are accepted.
 *  - subagent input is { agent, description, prompt, background } (V1 used
 *    subagent_type / task_id / artifact_version / operation).
 *  - the call id is `event.id`; the parent session is `event.sessionID`.
 *  - there is no client.app.log domain, so the fork log goes to stderr as before.
 *
 * Behaviour is preserved from ../plugin/orchestration-guard.js:
 *  - max active subagent dispatches per parent (default 3),
 *  - identical-request dedup by stable hash,
 *  - fork/retry cause logging.
 *
 * Enforcement can be downgraded or disabled by environment:
 *   OPENCODE_ORCHESTRATION_GUARD = enforce (default) | log | off
 */
import { Plugin } from "@opencode/plugin"
import { FanoutGuard, formatForkLog } from "./lib/orchestration_guard.js"

const MODE = (process.env.OPENCODE_ORCHESTRATION_GUARD || "enforce").toLowerCase()
const MAX_ACTIVE = Number(process.env.OPENCODE_MAX_ACTIVE_SUBAGENTS || 3)

// V2 renamed the delegation tool `task` -> `subagent`. Accept both so the guard
// keeps working across the migration and with older clients.
const DISPATCH_TOOLS = new Set(["subagent", "task"])

const log = (entry) => {
  // Logging must never throw.
  try {
    process.stderr.write(`${formatForkLog(entry)}\n`)
  } catch {
    /* ignore */
  }
}

const normalizeInput = (input = {}) => ({
  subagentType: input.agent ?? input.subagent_type ?? input.subagentType,
  prompt: input.prompt ?? input.description ?? "",
})

export default Plugin.define({
  id: "orchestration-guard",
  async setup(ctx) {
    const guards = new Map() // parentId -> FanoutGuard
    const inflight = new Map() // callID -> { parentId, childId, key }

    const guardFor = (parentId) => {
      if (!guards.has(parentId)) guards.set(parentId, new FanoutGuard({ maxActive: MAX_ACTIVE }))
      return guards.get(parentId)
    }

    await ctx.tool.hook("execute.before", (event) => {
      try {
        if (MODE === "off") return
        if (!DISPATCH_TOOLS.has(event.tool)) return

        const input = event.input ?? {}
        const parentId = event.sessionID ?? "root"
        const childId = event.id
        const { subagentType, prompt } = normalizeInput(input)
        const guard = guardFor(parentId)

        const decision = guard.beforeTask({ parentId, childId, subagentType, prompt })
        log(decision)

        if (decision.decision !== "allow" && MODE === "enforce") {
          const why =
            decision.decision === "block"
              ? `active subagents (${decision.active}) would exceed limit ${MAX_ACTIVE}`
              : "an identical request already exists (deduplicated)"
          throw new Error(`[orchestration-guard] blocked subagent dispatch: ${why}`)
        }

        if (decision.decision === "allow") {
          inflight.set(childId, { parentId, childId: decision.childId, key: decision.key })
        }
      } catch (err) {
        // Re-throw only our intentional blocks; never let an internal fault escape.
        if (err && String(err.message).includes("[orchestration-guard]")) throw err
      }
    })

    await ctx.tool.hook("execute.after", (event) => {
      try {
        if (!DISPATCH_TOOLS.has(event.tool)) return
        const rec = inflight.get(event.id)
        if (!rec) return
        guardFor(rec.parentId).afterTask({
          parentId: rec.parentId,
          childId: rec.childId,
          key: rec.key,
          reusable: true,
        })
        inflight.delete(event.id)
      } catch {
        /* never throw from after-hook */
      }
    })
  },
})
