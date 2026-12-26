/** Run with node tests/cordis_session.mjs <DSH directory containing node_modules>. */
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { createRequire } from 'node:module'
import { setImmediate as tick } from 'node:timers/promises'
import * as mind from '../index.js'

const runtime = process.argv[2] || process.env.DSH_RUNTIME_DIR || 'D:/deepseek/resources/app/dsh'
const resolve = createRequire(join(runtime, 'package.json')).resolve
const load = name => import(pathToFileURL(resolve('@deepseek-ai/' + name)))
const { Context } = await load('cordis')
const { emitAgentEvent } = await load('dsh-agent')
const root = new Context()
root.plugin((await load('cordis-plugin-timer')).default)
for (const name of ['session', 'session-projection', 'agent', 'llm', 'system-prompt', 'tools', 'agent-loop']) {
  root.plugin((await load('dsh-' + name)).default)
}
await tick()
assert.ok(root.agentLoop)
const cwd = mkdtempSync(join(tmpdir(), 'mind-cordis-'))
const dbPath = join(cwd, 'test.sqlite')
const logFile = join(cwd, 'mind.log')
Object.assign(process.env, { MIND_DB_PATH: dbPath, QINGYI_VECTOR_ENABLED: '0',
  QINGYI_VECTOR_DB_PATH: '', QINGYI_PRIVATE_CHAT_DIR: cwd })
let api
const handles = []
try {
  root.plugin({ ...mind, apply(ctx) {
    api = mind.apply(ctx, { scopeCwd: cwd, dbPath, logFile, handoffTurns: 0, allowedSessionIds: ['main','child','other','owned'] })
  } })
  await tick()
  assert.ok(api, 'memory plugin did not activate')
  await api.worker.ensureStarted()
  const calls = []
  api.worker.call = async (op, p) => {
    calls.push([op, p.session_id])
    return { context_text: 'test-only' }
  }
  for (const [sessionId, meta] of [
    ['main', { cwd }],
    ['child', { cwd, origin: 'subagent', parentSession: 'main', delegationDepth: 1 }],
    ['other', { cwd: join(cwd, 'other') }],
    ['owned', {cwd}],
    ['unlisted', {cwd}],
  ]) {
    const handle = await root.agents.create({ sessionId, meta, parentAgent: sessionId === 'owned' ? root.agents.get('main') : undefined })
    handles.push(handle)
    const agent = root.agents.get(sessionId)
    assert.ok(Context.is(agent.ctx))
    const step = await root.tools.resolve({ agent, signal: new AbortController().signal })
    const tools = [...step.view(agent).values()].filter(t => t.name.startsWith('mind_'))
    assert.equal(tools.length, sessionId === 'main' ? 5 : 0, sessionId)
    for (const tool of tools) {
      assert.equal(root.tools.get(tool.name), undefined)
      assert.equal((await tool.execute({}, {})).ok, false)
      assert.equal((await tool.execute({}, {agent, sessionId:'foreign'})).ok, false)
    }
    if (sessionId === 'main') {
      const recall = tools.find(t => t.name === 'mind_recall')
      assert.equal((await recall.execute({query:'sample'}, {agent})).text, 'test-only')
    }
    step.dispose()
    emitAgentEvent(root, agent, 'agent/inbox/inserted', {
      agent, message: { role: 'user', content: 'test', source: { kind: 'user' } },
    })
    await tick()
  }
  assert.doesNotMatch(readFileSync(logFile, 'utf8'), /\[warn\]/)
  assert.deepEqual(calls, [['prepare_context', undefined], ['prepare_context', 'main']])
  console.log('PASS: DSH created five sessions. Only main admitted five tools and requested context.')
} finally {
  for (const handle of handles.reverse()) await handle.dispose()
  await api?.worker.stop()
  rmSync(cwd, { recursive: true, force: true, maxRetries: 5 })
}
