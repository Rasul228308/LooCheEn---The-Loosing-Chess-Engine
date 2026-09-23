import test from "node:test"
import assert from "node:assert/strict"
import { FanoutGuard, promptHash, dedupKey } from "./orchestration_guard.js"

test("promptHash is stable and content-sensitive", () => {
  assert.equal(promptHash("abc"), promptHash("abc"))
  assert.notEqual(promptHash("abc"), promptHash("abd"))
})

test("dedupKey changes with task/prompt/version/operation", () => {
  const a = dedupKey({ taskId: "t", promptHash: "p", artifactVersion: "v1", operation: "read" })
  assert.equal(a, dedupKey({ taskId: "t", promptHash: "p", artifactVersion: "v1", operation: "read" }))
  assert.notEqual(a, dedupKey({ taskId: "t", promptHash: "p", artifactVersion: "v2", operation: "read" }))
  assert.notEqual(a, dedupKey({ taskId: "t", promptHash: "p", artifactVersion: "v1", operation: "write" }))
})

test("allows up to the fan-out limit and blocks beyond it", () => {
  const g = new FanoutGuard({ maxActive: 3 })
  for (let i = 0; i < 3; i++) {
    const d = g.beforeTask({ parentId: "P", childId: `c${i}`, subagentType: "explore", prompt: `q${i}` })
    assert.equal(d.decision, "allow")
  }
  const blocked = g.beforeTask({ parentId: "P", childId: "c3", subagentType: "explore", prompt: "q3" })
  assert.equal(blocked.decision, "block")
  assert.equal(blocked.cause, "fanout_limit_exceeded")
  assert.equal(g.activeCount("P"), 3)
})

test("releases a slot after a task completes", () => {
  const g = new FanoutGuard({ maxActive: 1 })
  const d = g.beforeTask({ parentId: "P", childId: "c0", prompt: "q0" })
  assert.equal(d.decision, "allow")
  assert.equal(g.beforeTask({ parentId: "P", childId: "c1", prompt: "q1" }).decision, "block")
  g.afterTask({ parentId: "P", childId: "c0" })
  assert.equal(g.beforeTask({ parentId: "P", childId: "c1", prompt: "q1" }).decision, "allow")
})

test("reuses a stored result for an identical request", () => {
  const g = new FanoutGuard({ maxActive: 3 })
  const spec = { parentId: "P", childId: "c0", taskId: "T", prompt: "same", artifactVersion: "v1", operation: "audit" }
  const first = g.beforeTask(spec)
  assert.equal(first.decision, "allow")
  g.afterTask({ parentId: "P", childId: "c0", key: first.key, result: "cached", reusable: true })
  const second = g.beforeTask({ ...spec, childId: "c1" })
  assert.equal(second.decision, "dedup")
  assert.equal(second.result, "cached")
})

test("does not dedup a materially different request", () => {
  const g = new FanoutGuard({ maxActive: 3 })
  const first = g.beforeTask({ parentId: "P", taskId: "T", childId: "c0", prompt: "a", artifactVersion: "v1", operation: "audit" })
  g.afterTask({ parentId: "P", childId: "c0", key: first.key, result: "x", reusable: true })
  const diff = g.beforeTask({ parentId: "P", taskId: "T", childId: "c1", prompt: "b", artifactVersion: "v1", operation: "audit" })
  assert.equal(diff.decision, "allow")
})
