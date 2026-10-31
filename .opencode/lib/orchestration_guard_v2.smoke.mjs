/**
 * Smoke test for the V2 orchestration-guard port.
 *
 * Runs the plugin's setup against a stub ctx and drives the registered hooks
 * directly, so it verifies wiring without starting a session or an LLM call.
 *
 * Run from .opencode/:  node lib/orchestration_guard_v2.smoke.mjs
 */
import assert from "node:assert/strict"
import plugin from "../plugins/orchestration-guard/index.js"

const hooks = new Map()
const ctx = {
  tool: {
    hook: async (name, cb) => {
      hooks.set(name, cb)
      return { dispose() {} }
    },
  },
}

assert.equal(plugin.id, "orchestration-guard")
await plugin.setup(ctx)

const before = hooks.get("execute.before")
const after = hooks.get("execute.after")
assert.ok(before, "execute.before must be registered")
assert.ok(after, "execute.after must be registered")

const dispatch = (id, agent, prompt) =>
  before({ tool: "subagent", sessionID: "ses_test", agent: "build", messageID: "msg", id, input: { agent, description: "d", prompt } })

// Three concurrent dispatches are allowed.
dispatch("c1", "explore", "task one")
dispatch("c2", "explore", "task two")
dispatch("c3", "general", "task three")

// The fourth exceeds the default budget of 3.
assert.throws(() => dispatch("c4", "explore", "task four"), /exceed limit 3/)

// Settling one frees a slot.
after({ tool: "subagent", sessionID: "ses_test", agent: "build", messageID: "msg", id: "c1", input: {}, status: "completed", result: {} })
dispatch("c5", "explore", "task five")

// A previously completed identical prompt is deduplicated.
assert.throws(() => dispatch("c6", "explore", "task one"), /deduplicated/)

// Non-dispatch tools pass through untouched.
assert.doesNotThrow(() => before({ tool: "read", sessionID: "ses_test", agent: "build", messageID: "msg", id: "r1", input: {} }))

// Settle the rest so the budget is free.
for (const id of ["c2", "c3", "c5"]) {
  after({ tool: "subagent", sessionID: "ses_test", agent: "build", messageID: "msg", id, input: {}, status: "completed", result: {} })
}

// The V1 tool name (task) keeps working during migration.
assert.doesNotThrow(() =>
  before({ tool: "task", sessionID: "ses_test", agent: "build", messageID: "msg", id: "c7", input: { subagent_type: "explore", prompt: "task seven" } }),
)

console.log("orchestration-guard V2 smoke test: OK")
