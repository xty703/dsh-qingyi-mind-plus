// Direct runs and the Python harness use separate temporary stores.
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import { apply } from '../index.js'

import { tmpdir } from 'node:os'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
if (process.argv.length === 2) {
  for (const test of ['race','scope','cordis','tools','cooldown','failure','disabled','round4','carbon']) {
    const temp = mkdtempSync(join(tmpdir(), 'mind-hooks-'))
    try {
      execFileSync(process.execPath, [fileURLToPath(import.meta.url), temp, 'python', test], {stdio:'inherit'})
      console.log('PASS', test)
    } finally { rmSync(temp, {recursive:true, force:true, maxRetries:5}) }
  }
  process.exit(0)
}
const [cwd, pythonPath, mode] = process.argv.slice(2)
assert.ok(cwd && pythonPath && mode)
Object.assign(process.env, {MIND_DB_PATH:join(cwd,'test.sqlite'), QINGYI_PRIVATE_CHAT_DIR:cwd,
  QINGYI_VECTOR_ENABLED:'0', QINGYI_VECTOR_DB_PATH:''})
const logFile = join(cwd, 'qingyi-mind.log')
const hooks = {}, tools = {}, agents = []
function makeAgent(id) {
  const local = {}
  const a = { session: { id, header: { cwd } }, local, mounted: '',
    ctx: {
      on(k, fn) { local[k] = fn },
      systemPrompt: { context({ text }) { a.mounted = text; return () => { a.mounted = '' } } },
    } }
  agents.push(a)
  return a
}
const main = makeAgent('main'), qq = makeAgent('qq')
const ctx = {
  agents: { list: () => agents },
  on(k, fn) { hooks[k] = fn },
  inject(deps, fn) { fn({ tools: { register(t) { tools[t.name] = t } } }) },
}
const { worker, refreshContextFor, flushWrites } = apply(ctx, {
  dbPath: join(cwd, 'test.sqlite'), pythonPath, scopeCwd: cwd, logFile, handoffTurns: 0,
  allowSyncFallback: mode !== 'disabled',
})
const inbox = (agent, content) => {
  const message = { content, role: 'user', source: { kind: agent === qq ? 'qq' : 'user' } }
  hooks['agent/inbox/inserted']({ agent, message })
  agent.local['agent/inbox/inserted']?.({ agent, message })
  hooks['session/event'](agent.session, { type: 'user/message', data: message })
}
function stream(agent, content, extra = {}, send = opt => [opt.messages[0].content]) {
  const messages = [{ role: 'user', content }]
  const value = hooks['llm/stream'].call({ stream: send },
    { sessionId: agent.session.id, messages, ...extra }, () => [content])
  assert.equal(messages[0].content, content)
  return value
}
const collect = async iterable => (await Array.fromAsync(iterable)).join('')
const log = () => readFileSync(logFile, 'utf8')
const remember = (text, args = {}) => tools.mind_remember.execute({ kind: 'belief', text, ...args }, {agent:main})

async function testRace() {
  const calls = [], records = []
  worker.call = async (op, p) => {
    if (op === 'record_turn') { records.push(p); return {} }
    if (op === 'complete_commitment') return { ok: true }
    assert.equal(op, 'prepare_context')
    const task = Promise.withResolvers()
    calls.push({ ...task, p })
    return task.promise
  }
  const body = '合成私聊正文  标记'
  inbox(main, body)
  const a = stream(main, body + '<tail-note>ignored</tail-note>')
  assert.equal(typeof a.then, 'undefined')
  assert.equal(typeof a[Symbol.asyncIterator], 'function')
  let done = false
  const got = collect(a).then(v => { done = true; return v })
  const b = collect(stream(main, body))
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(done, false)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].p.user_text, '合成私聊正文 标记')
  inbox(qq, body)
  const other = collect(stream(qq, body))
  calls[1].resolve({context_text:'QQ-only'})
  calls[0].resolve({context_text:'main-only'})
  assert.ok((await got).endsWith('main-only'))
  assert.ok((await b).endsWith('main-only'))
  assert.ok((await other).endsWith('QQ-only'))
  assert.ok((await collect(stream(main, body))).endsWith('main-only'))
  for (const a of [main, qq]) a.local['agent/turn-stopping']()
  await flushWrites()
  assert.deepEqual(records.map(r => r.session_id), ['main', 'qq'])

  const noInbox = stream(main, body)
  assert.equal(calls.length, 2)
  const read = collect(noInbox)
  assert.equal(calls.length, 3)
  calls[2].resolve({context_text:'first', session_handoff:'once'})
  // The main session already consumed its first turn.
  assert.equal(await read, body)

  inbox(main, 'old')
  const old = collect(stream(main, 'old'))
  inbox(main, 'new')
  calls[4].resolve({context_text:'fresh'})
  await refreshContextFor(main, 'new')
  calls[3].reject(new Error(body))
  assert.equal(await old, 'old')
  assert.equal(main.mounted, '')
  assert.match(await collect(stream(main, 'new')), /fresh$/)

  inbox(main, 'change')
  const stale = collect(stream(main, 'change'))
  await tools.mind_complete.execute({id:'cmt_test'}, {agent:main})
  const current = refreshContextFor(main, 'change')
  calls[6].resolve({context_text:'updated'})
  await current
  calls[5].resolve({context_text:'stale'})
  assert.equal(await stale, 'change')
  assert.equal(main.mounted, '')
  assert.match(await collect(stream(main, 'change')), /updated$/)

  const clock = Date.now
  try {
    Date.now = () => Date.parse('2026-12-22T15:59:59Z')
    const day = collect(stream(main, '跨日'))
    Date.now = () => Date.parse('2026-12-22T16:00:00Z')
    calls[7].resolve({context_text:'yesterday'})
    assert.equal(await day, '跨日')
  } finally { Date.now = clock }

  const controller = new AbortController()
  const cancelled = collect(stream(qq, 'abort', {signal: controller.signal}))
  controller.abort()
  assert.equal(await cancelled, '')
  calls[8].resolve({context_text:'late'})
  let closed = false
  const iter = stream(qq, 'close', {}, async function* () {
    try { yield 'one'; yield 'two' } finally { closed = true }
  })
  const first = iter.next()
  calls[9].resolve({context_text:'ctx'})
  assert.equal((await first).value, 'one')
  await iter.return()
  assert.ok(closed)
  const one = makeAgent('one')
  const once = collect(stream(one, 'hi'))
  const repeat = collect(stream(one, 'hi'))
  calls[10].resolve({context_text:'continuity', session_handoff:'once'})
  assert.deepEqual((await Promise.all([once, repeat])).sort(), ['hi','hi\n\ncontinuity'])
  assert.equal(calls.length, 11)
  assert.doesNotMatch(log(), /合成私聊|q=|sync fallback/)
  assert.match(log(), /rid=\S+ chars=\d+ cache=miss:inflight ms=\d+/)
  assert.match(log(), /cache=hit/)
}

async function testCordisContext() {
  const calls = []
  worker.call = async (op, p) => {
    calls.push([op, p.session_id])
    return {context_text:'main only'}
  }
  const unexpected = []
  function scoped(agent) {
    agent.ctx = new Proxy(agent.ctx, {
      get(target, key) {
        if (key === Symbol.for('cordis.is')) return true
        if (typeof key === 'symbol' || key in target) return target[key]
        unexpected.push(key)
        throw new Error('cannot get property "' + key + '" without inject')
      },
    })
    hooks['agent/created']({ agent, source: 'startup' })
    return agent
  }
  const a = scoped(makeAgent('normal'))
  assert.equal(typeof a.local['agent/turn-stopping'], 'function')
  inbox(a, 'hello')
  assert.equal(await collect(stream(a, 'hello', {ctx:a.ctx})), 'hello\n\nmain only')
  const child = makeAgent('child')
  child.session.header.origin = 'subagent'
  scoped(child)
  assert.equal(child.local['agent/turn-stopping'], undefined)
  assert.equal(await collect(stream(child, 'hello')), 'hello')
  assert.deepEqual(calls, [['prepare_context', 'normal']])
  assert.deepEqual(unexpected, [])
  const broken = makeAgent('broken')
  Object.defineProperty(broken, 'ctx', {get() { throw new Error('unavailable') }})
  assert.doesNotThrow(() => hooks['agent/created']({agent:broken}))
  assert.match(log(), /agent\/created mount skipped/)
}

async function testScope() {
  const ops = []
  worker.call = async (op,p) => { ops.push(op); return {context_text:'secret'} }
  assert.equal(Object.keys(tools).length, 5)
  for (const tool of Object.values(tools)) {
    for (const context of [undefined, {}, {sessionId:''}, {sessionId:'no'}, {agent:main, sessionId:'qq'},
        {agent:main, isSubagent:true}, {session:{id:'no',header:{cwd}}}]) {
      assert.deepEqual(await tool.execute({}, context), {ok:false, text:'当前会话不可用。'})
    }
  }
  for (const [i, update] of [
    a => { a.session.header.cwd = '' }, a => { delete a.session.header.cwd },
    a => { a.session.header.cwd = join(cwd, 'other') }, a => { a.session.header.cwd = '.' },
    a => { a.session.header.origin = 'subagent' }, a => { a.session.header.delegationDepth = 1 },
    a => { a.session.parentSessionId = 'main' }, a => { a.session.header.parentSession = 'main' },
    a => { a.session.subagent = {} }, a => { a.kind = 'subagent' },
    a => { a.role = 'sub-agent' }, a => { a.isSubagent = true },
    a => { a.ctx.isSubagent = true }, a => { a.context = { role: 'subagent' } },
  ].entries()) {
    const a = makeAgent('child'+i)
    update(a)
    hooks['agent/created']({agent:a})
    inbox(a, 'private')
    await refreshContextFor(a, 'private')
    assert.equal(await collect(stream(a,'private')), 'private')
    assert.equal(a.mounted,'')
    a.local['agent/turn-stopping']?.()
    assert.equal((await tools.mind_recall.execute({query:'private'}, {agent:a})).ok, false)
  }
  for (const extra of [{sessionId:''}, {sessionId:'unregistered'}, {isSubagent:true},
      {context:{parentSessionId:'main'}}, {agent:{role:'subagent'}}]) {
    assert.equal(await collect(stream(main,'private',extra)), 'private')
  }
  hooks['agent/inbox/inserted']({agent:main, context:{isSubagent:true},message:{content:'private'}})
  main.local['agent/turn-stopping']()
  await flushWrites()
  assert.deepEqual(ops, [])
}

async function testCooldown() {
  const text = '青瓷花瓶釉色选了梅子青'
  const event = await worker.call('record_turn', {user_text:text, session_id:'other', turn_id:'old'})
  assert.ok((await remember(text, {source_event_id:event.user_event_id})).ok)
  const call = worker.call.bind(worker)
  let prepares = 0
  worker.call = (op, ...args) => {
    if (op === 'prepare_context') prepares++
    return call(op, ...args)
  }
  const hits = []
  for (let i = 1; i <= 8; i++) {
    inbox(main, '青瓷花瓶釉色')
    const tail = await collect(stream(main, '青瓷花瓶釉色'))
    assert.match(tail, /今日实况/)
    if (tail.includes('梅子青')) hits.push(i)
    main.local['agent/turn-stopping']()
    await flushWrites()
  }
  assert.equal(prepares, 8)
  assert.deepEqual(hits, [1, 4])
  assert.doesNotMatch(log(), /sync fallback|青瓷花瓶/)
}

async function testTools() {
  const entry = await remember('Orion 青瓷花瓶是蓝色')
  assert.ok(entry.ok, entry.text)
  const task = await tools.mind_remember.execute({kind:'goal', text:'预订展览门票'}, {agent:main})
  assert.ok(task.ok, task.text)
  inbox(main, 'Orion 青瓷花瓶')
  const prompt = await collect(stream(main, 'Orion 青瓷花瓶'))
  assert.match(prompt, /预订展览门票/)
  assert.doesNotMatch(prompt, /自然记得/)
  const recall = await tools.mind_recall.execute({query:'Orion 青瓷花瓶'}, {agent:main})
  assert.ok(recall.text.includes('['+entry.belief_id+']'), recall.text)
  assert.match(recall.text, /未核实/)
  assert.doesNotMatch(recall.text, /心智|今日实况|语气|预订展览门票/)
  const quote = '今天喜欢乌龙茶'
  const event = await worker.call('record_turn', {user_text:quote, session_id:'main', turn_id:'t-1'})
  const args = { quote, source_event_id:event.user_event_id }
  const revise = () => tools.mind_revise.execute({
    ...args, belief_id:entry.belief_id, new_text:'喜欢乌龙茶', reason:'更正',
  }, {agent:main})
  for (const res of [await revise(), await remember('喜欢乌龙茶', args)]) {
    assert.equal(res.ok,false)
    assert.match(res.text, /qualifier_dropped.*「今天」/)
    assert.doesNotMatch(res.text, /乌龙茶/)
  }
  worker.call = async () => ({ok:false, error:'SQL', reasons:['negation_dropped','SQL'],
    missing_modifiers:['不','其它窗口']})
  assert.match((await revise()).text, /negation_dropped.*「不」/)
  assert.doesNotMatch((await revise()).text, /SQL|其它窗口/)
  worker.call = async () => { throw new Error('SQL Stack') }
  assert.doesNotMatch((await revise()).text, /SQL|Stack/)
  assert.doesNotMatch((await remember('foo', args)).text, /SQL|Stack/)
  assert.doesNotMatch(log(), /sync fallback|乌龙茶|Orion/)
}

async function testFailure() {
  let count = 0
  worker.call = async () => { count++; throw new Error('worker_exited') }
  inbox(main, 'fallback')
  const result = await collect(stream(main, 'fallback'))
  assert.equal(count, 1)
  if (mode === 'disabled') {
    assert.equal(result, 'fallback')
    assert.doesNotMatch(log(), /sync fallback/)
  } else {
    assert.match(result, /今日实况/)
    assert.match(log(), /sync fallback ok/)
  }
  worker.call = async () => { throw new Error('worker_timeout(prepare_context,2500ms)') }
  inbox(main, 'timeout')
  assert.equal(await collect(stream(main,'timeout')), 'timeout')
}
async function testCarbon() {
  const first = '那我再下个反重力的CLI，你是不是就能调carbon模型了'
  const follow = '为什么只能调那俩模型，是没登录吗'
  for (const [i, text] of ['我用过Carbon测试量化','那完了，我用的不是neon，我用的是carbon'].entries()) {
    await worker.call('record_turn', {user_text:text, session_id:'old', turn_id:'old:'+i, now:1796000000+i})
  }
  await worker.call('add_goal',{text:'整理书架'})
  const call = worker.call.bind(worker)
  const records = []
  worker.call = (op,p,...rest) => {
    if (op === 'record_turn') records.push(p)
    return call(op,p,...rest)
  }
  for (const text of [first,follow]) {
    inbox(main,text)
    const result=await collect(stream(main,text))
    assert.equal(result.split('<心智>').length,2)
    assert.match(result.split('<心智>')[1],/carbon/i)
    assert.match(result,/【记着的事】[\s\S]*整理书架/)
    main.local['agent/turn-stopping']()
    await flushWrites()
  }
  assert.deepEqual(records.map(p=>p.user_text),[first,follow])
  assert.ok(records.every(p=>!('query_hints' in p)))
}

async function testRound4() {
  const dbPath = join(cwd, 'must-not-exist.sqlite')
  const warnings = []
  const idle = {on(){}, agents:{list:()=>[]}, logger:{warn:m=>warnings.push(m)}}
  for (const config of [{}, {scopeCwd:cwd}, {dbPath}, {scopeCwd:'.',dbPath},
      {scopeCwd:join(cwd,'absent'),dbPath}, {scopeCwd:cwd,dbPath:cwd}]) {
    assert.equal(apply(idle,config), undefined)
  }
  assert.equal(warnings.length,6)
  const unbound = apply(idle,{scopeCwd:cwd,dbPath})
  assert.equal(unbound.worker.isRunning(),false)
  await unbound.worker.stop()
  assert.equal(existsSync(dbPath),false)
  const params = []
  worker.call = async (op,p) => {
    if (op === 'prepare_context') params.push(p)
    return {context_text:'<心智>【记着的事】</心智>'}
  }
  const turn = async (agent, q, history=[]) => {
    inbox(agent,q)
    const messages = [...history,{role:'user',content:q}]
    const tail = await collect(stream(agent,q,{messages},o=>[o.messages.at(-1).content]))
    assert.equal(tail,q+'\n\n<心智>【记着的事】</心智>')
    assert.equal(agent.mounted,'')
    agent.local['agent/turn-stopping']()
    await flushWrites()
    return params.at(-1)
  }
  const history = Array(12).fill({role:'assistant',content:'test'})
  await turn(main,'那我再下个反重力的CLI，你是不是就能调carbon模型了',history)
  assert.deepEqual((await turn(qq,'那个呢')).query_hints,[])
  const follow = await turn(main,'【QQ消息】为什么只能调那俩模型，是没登录吗')
  assert.deepEqual(follow.query_hints,['carbon','反重力'])
  assert.equal(follow.compressed,true)
  assert.deepEqual((await turn(main,'它呢')).query_hints,[])
  for (const q of ['那俩改用Neon吗','刚才那个华为呢','那个'+'啊'.repeat(35),'我们换个话题']) {
    await turn(main,'Carbon API HTTP 模型')
    assert.deepEqual((await turn(main,q)).query_hints,[])
  }
  const long = '我还在纠结到底要不要开源，怕咱这套发出去以后别人用不起来。可要是不发，我总觉得还有bug，自己又看不出来。'
  await turn(main,'清漪最近怎么样了')
  await turn(main,'我想再测一下')
  await turn(main,'有点担心还有 BUG')
  assert.deepEqual((await turn(qq,long)).query_hints,[])
  const project = await turn(main,long)
  assert.equal(project.user_text,long)
  assert.deepEqual(project.query_hints,['清漪'])
  assert.deepEqual((await turn(main,'咱这套再等等吗')).query_hints,[])
  await turn(main,'清漪')
  assert.deepEqual((await turn(main,'咱这套和 Neon 呢')).query_hints,[])
  assert.deepEqual((await turn(main,long)).query_hints,['neon'])
  await turn(main,'换个话题')
  assert.deepEqual((await turn(main,long)).query_hints,[])
  const clock = Date.now
  await turn(main,'Carbon')
  try {
    Date.now = () => clock()+181000
    assert.deepEqual((await turn(main,'怎么又这样')).query_hints,[])
    assert.deepEqual((await turn(main,long)).query_hints,[])
  } finally { Date.now=clock }
  const summary = [{role:'user',content:'【压缩摘要】测试'}]
  assert.equal((await turn(main,'新内容',summary)).compressed,true)
  assert.equal((await turn(main,'下一步',summary)).compressed,false)
  hooks['session/event'](main.session,{type:'compaction/end',data:{error:'failed'}})
  assert.equal((await turn(main,'新的消息')).compressed,false)
  hooks['session/event'](main.session,{type:'compaction/end',data:{}})
  assert.equal((await turn(main,'继续')).compressed,true)
  inbox(main, '刷新')
  assert.equal(await collect(stream(main,'刷新\n\n<心智>旧</心智>')), '刷新\n\n<心智>【记着的事】</心智>')
  const count=params.length
  assert.equal(await collect(stream(main,'tool',{messages:[{role:'assistant'},{role:'tool'},{role:'user',content:'tool'}]})),'tool')
  assert.equal(params.length,count)
  hooks['session/event'](main.session,{type:'working-directory/change',data:{cwd:join(cwd,'other')}})
  assert.equal((await tools.mind_recall.execute({query:'x'},{agent:main})).ok,false)
  assert.equal(await collect(stream(main,'private')),'private')
}
try {
  await worker.ensureStarted()
  await ({race:testRace, scope:testScope, cordis:testCordisContext, tools:testTools, cooldown:testCooldown,
    carbon:testCarbon, round4:testRound4, failure:testFailure, disabled:testFailure})[mode]()
} finally { await worker.stop() }

