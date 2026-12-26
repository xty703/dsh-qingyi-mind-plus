import test from 'node:test'
import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from 'node:fs'
import { tmpdir, homedir } from 'node:os'
import { join } from 'node:path'
import { apply } from '../index.js'
import { createVisionBridge } from '../vision_bridge.js'

const root = mkdtempSync(join(tmpdir(), 'qingyi-recall-'))
Object.assign(process.env, {
  HOME: root, USERPROFILE: root, MIND_DB_PATH: join(root, 'test.sqlite'),
  QINGYI_PRIVATE_CHAT_DIR: root, QINGYI_VECTOR_DB_PATH: '', QINGYI_VECTOR_ENABLED: '0',
})
delete process.env.DEEPSEEK_API_KEY
assert.equal(homedir(), root)
test.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 5 }))

const user = content => ({ role: 'user', content })
const assistant = { role: 'assistant' }
const tool = (id, content, name = 'web_fetch') => ({ role: 'tool', tool_call_id: id, content, name })
const toolResult = text => ({ content: [{ type: 'text', text }] })
const result = id => ({ context_text: `<心智联想>\n- ${id}\n</心智联想>`, recall_ids: [id] })
const summary = '天文台的Orion望远镜正在观测木星'
const ok = () => Response.json({ choices: [{ message: { content: summary } }] })
const image = { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AQID' } }
const caption = '（宝宝发来了图片，没有配字）'

function harness(t, config = {}, real = false) {
  const handlers = {}, local = {}, calls = [], logs = []
  const agent = { id: 'main', session: { id: 's', header: { cwd: root } }, ctx: { on(k,f) { local[k] = f } } }
  const agents = []
  const api = apply({
    logger: { info: line => logs.push(line) },
    agents: { list: () => agents }, on(k,f) { handlers[k] = f },
  }, { scopeCwd: root, dbPath: join(root, randomUUID() + '.sqlite'), handoffTurns: 0, ...config })
  t.after(() => api.worker.stop())
  if (!real) api.worker.ensureStarted = async () => {}
  agents.push(agent)
  handlers['agent/created']({agent})
  if (!real) api.worker.call = async (op, params, ms) => {
    calls.push({ op, params, ms })
    return op === 'recall_for_tool' ? result('b' + calls.length)
      : { context_text: '<心智>首轮</心智>', recall_ids: ['first'] }
  }
  function inbox(content) {
    const message = { ...user(content), source: { kind: 'qq' } }
    handlers['agent/inbox/inserted']({ agent, message })
    handlers['session/event'](agent.session, { type: 'user/message', data: message })
  }
  async function run(messages, extra = {}) {
    const original = structuredClone(messages)
    const runtime = { stream: copy => handlers['llm/stream'].call(runtime, copy, () => [copy.messages]) }
    const stream = handlers['llm/stream'].call(runtime, { sessionId: 's', messages, ...extra }, () => [messages])
    assert.equal(typeof stream.then, 'undefined')
    const output = await Array.fromAsync(stream)
    assert.deepEqual(messages, original)
    assert.equal(output.length, extra.signal?.aborted ? 0 : 1)
    return output[0]
  }
  async function post(exec, input, decision) {
    let forwards = 0
    const output = await handlers['tools/post-execute']({ name: 'web_fetch', agent, ...exec }, input, async () => {
      forwards++
      return decision
    })
    assert.equal(forwards, 1)
    return output
  }
  return { ...api, calls, logs, post, run, inbox, stop: () => local['agent/turn-stopping']({ agent }) }
}

test('tools/post-execute appends to downstream content and preserves additionalContexts', async t => {
  const { post, calls, logs } = harness(t)
  const input = toolResult('原始工具结果')
  const content = Object.freeze([image, ...toolResult('下游改写后的结果').content])
  const additionalContexts = [user('附加上下文')]
  const decision = Object.freeze({ kind: 'accept', content, additionalContexts, value: undefined })
  const got = await post({ name: 'bili_subtitle', callId: 'x', agent: { id: 'main' } }, input, decision)
  assert.deepEqual(got, {
    kind: 'accept', additionalContexts,
    content: [...content, { type: 'text', text: result('b1').context_text }],
  })
  assert.equal(got.additionalContexts, additionalContexts)
  assert.equal(got.content[0], image)
  assert.equal(got.content[1], content[1])
  assert.deepEqual(input, toolResult('原始工具结果'))
  assert.deepEqual(calls, [{
    op: 'recall_for_tool', params: { session_id: 's', body: '下游改写后的结果', exclude_ids: [] }, ms: 500,
  }])
  assert.match(logs.at(-1), /tools\/post-execute recalled tool=bili_subtitle ids=1 ms=\d+$/)
})

test('both hooks ignore tools outside the strict allowlist', async t => {
  const { post, run, calls } = harness(t)
  for (const base of ['read', 'bili_video_info', 'bili_search', 'bili_comments', 'bili_danmaku',
    'qq_space_detail', 'qq_space_list', 'qq_space_feeds', 'web_search', 'search_web']) {
    for (const name of [base, 'mcp__provider__' + base]) {
      const decision = { kind: 'accept' }
      assert.equal(await post({ name }, toolResult('工具正文'), decision), decision)
      const messages = [assistant, tool('x', '工具正文', name)]
      assert.equal(await run(messages), messages)
    }
  }
  assert.equal(calls.length, 0)
})

test('tools/post-execute accepts subtitles and web fetches and resets state each turn', async t => {
  const { post, inbox } = harness(t)
  for (const name of ['bili_subtitle', 'mcp__bili__bili_subtitle', 'web_fetch', 'mcp__web__web_fetch']) {
    inbox('查询 ' + name)
    const input = toolResult('同一段正文')
    const got = await post({ name, id: 'same' }, input)
    assert.equal(got.kind, 'accept')
    assert.equal(got.content[0], input.content[0])
    assert.equal(input.content.length, 1)
    assert.match(got.content[1].text, /^<心智联想>/)
  }
})

test('tools/post-execute passes through errors, non-read tools, child and foreign contexts, block and value', async t => {
  const { post, calls } = harness(t)
  const input = toolResult('正文')
  const accept = { kind: 'accept' }
  for (const name of ['mind_recall', 'mind_remember', 'mcp__mind__mind_recall', 'write', 'edit',
    'bash', 'system', 'mcp__bili__write', 'fake_web_search', 'mcp__bili__bili_search_more']) {
    assert.equal(await post({ name }, input, accept), accept)
  }
  for (const exec of [{ agent: { id: 'foreign' } }, { agent: null }, { context: { isSubAgent: true } },
    { agent: { id: 'main', parentId: 'other' } },
    { agent: { id: 'main', session: { id: 's', header: { cwd: join(root, 'other') } } } },
    { signal: AbortSignal.abort() }]) {
    assert.equal(await post(exec, input, accept), accept)
  }
  for (const bad of [{ ...input, isError: true }, { content: [image] }, toolResult(result('old').context_text)]) {
    assert.equal(await post({}, bad, accept), accept)
  }
  for (const decision of [{ kind: 'block', feedback: input.content },
    ...[null, false, 0, '', { ok: true }].map(value => ({ kind: 'accept', value }))]) {
    assert.equal(await post({}, input, decision), decision)
  }
  assert.equal(calls.length, 0)
  for (const cfg of [{ postToolRecall: false }, { postToolMaxPerTurn: 0 }, { recallBudget: 0 },
    { allowedSessionIds: ['other'] }]) {
    const off = harness(t, cfg)
    assert.equal(await off.post({}, input, accept), accept)
    assert.equal(off.calls.length, 0)
  }
})

test('tools/post-execute and llm/stream share call IDs, fingerprints, excluded IDs and budget', async t => {
  const { post, run, inbox, calls } = harness(t, { postToolMaxPerTurn: 2 })
  inbox('链接')
  await run([user('链接')])
  const got = await post({ callId: 'x' }, toolResult('第一篇'))
  assert.deepEqual(calls.at(-1).params.exclude_ids, ['first'])
  for (const target of [tool('x', '正文变了'), tool('y', '第一篇'), tool('z', got.content)]) {
    const messages = [assistant, target]
    assert.equal(await run(messages), messages)
  }
  assert.equal(calls.length, 2)
  await run([assistant, tool('second', '第二篇', 'mcp__bili__bili_subtitle')])
  assert.deepEqual(calls.at(-1).params.exclude_ids, ['first', 'b2'])
  assert.equal(await post({ id: 'third' }, toolResult('第三篇')), undefined)
  assert.equal(calls.length, 3)

  inbox('新链接')
  const first = await run([assistant, tool('x', '第一篇')])
  const toolCalls = () => calls.filter(c => c.op === 'recall_for_tool')
  const priorId = 'b' + calls.length
  assert.ok(first[1].content.endsWith(result(priorId).context_text))
  assert.equal(await post({ id: 'x' }, toolResult('正文变了')), undefined)
  assert.equal(await post({ id: 'y' }, toolResult('第一篇')), undefined)
  assert.equal(toolCalls().length, 3)
  await post({ id: 'z' }, toolResult('第二篇'))
  assert.equal(toolCalls().length, 4)
  assert.deepEqual(toolCalls().at(-1).params.exclude_ids, [priorId])
})

test('tools/post-execute shares busy state and discards late results across turns', async t => {
  const { worker, post, run, inbox } = harness(t)
  const pending = Promise.withResolvers()
  const started = Promise.withResolvers()
  worker.call = () => { started.resolve(); return pending.promise }
  const late = post({ id: 'old' }, toolResult('旧内容'))
  await started.promise
  const messages = [assistant, tool('other', '另一篇')]
  assert.equal(await run(messages), messages)
  inbox('新一轮')
  pending.resolve(result('late'))
  assert.equal(await late, undefined)
})

test('tools/post-execute fails open on timeout, abort and worker errors, then releases busy', async t => {
  const { worker, post } = harness(t)
  const decision = { kind: 'accept' }
  worker.call = () => new Promise(() => {})
  const start = Date.now()
  assert.equal(await post({}, toolResult('超时'), decision), decision)
  assert.ok(Date.now() - start < 900)
  const controller = new AbortController()
  worker.call = () => {
    controller.abort()
    return new Promise(() => {})
  }
  const beforeAbort = Date.now()
  assert.equal(await post({ signal: controller.signal }, toolResult('取消'), decision), decision)
  assert.ok(Date.now() - beforeAbort < 400)
  worker.call = async () => { throw Error('unavailable') }
  assert.equal(await post({}, toolResult('失败'), decision), decision)
  worker.call = async () => result('new')
  assert.equal((await post({}, toolResult('重试'))).content[1].text, result('new').context_text)
})

test('tools/post-execute validates UTF-8 bytes, characters, tags and unique IDs before spending budget', async t => {
  const { worker, post } = harness(t, { postToolMaxPerTurn: 2 })
  const good = { ...result('ok'), recall_ids: ['a', 'b'] }
  const decision = { kind: 'accept' }
  for (const [i, bad] of [
    { ...good, ok: false }, { ...good, recall_ids: [] }, { ...good, recall_ids: ['a', 'a'] },
    { ...good, recall_ids: ['a', 'b', 'c'] }, { ...good, recall_ids: [' '] },
    result('汉'.repeat(230)), result('a'.repeat(350)), result('<嵌套>'),
    { ...good, context_text: good.context_text + '外部文本' },
  ].entries()) {
    worker.call = async () => bad
    assert.equal(await post({}, toolResult('正文' + i), decision), decision)
  }
  worker.call = async () => good
  assert.equal((await post({}, toolResult('有效'))).content[1].text, good.context_text)
  worker.call = async () => result('b')
  assert.equal(await post({}, toolResult('已注入'), decision), decision)
})

test('whitelist, paired calls, last matching tool only, shallow copies', async t => {
  const { run, calls, inbox } = harness(t)
  for (const [i, name] of ['bili_subtitle','web_fetch','bili_subtitle','web_fetch','bili_subtitle'].entries()) {
    inbox('网址' + i)
    const call = { id: 'x', type: 'toolCall', name: 'mcp__video__' + name }
    const a = [ { tool_calls: [{ id: 'x', function: { name } }] }, { toolCall: call },
      { content: [call] }, {}, {} ][i]
    const target = { role: 'tool', toolCallId: 'x', content: [{type:'text', text:'视频标题'}] }
    if (i === 3) target.toolName = name
    if (i === 4) target.name = 'mcp__external__provider__' + name
    const messages = [user('网址'), { ...assistant, ...a }, tool('y','前文'), target, tool('z','文件','read')]
    const got = await run(messages)
    for (const n of [0,1,2,4]) assert.equal(got[n], messages[n])
    assert.equal(got[3].content[0], target.content[0])
    assert.match(got[3].content.at(-1).text, /^<心智联想>/)
    assert.equal(calls.at(-1).params.body, '视频标题')
    assert.equal(calls.at(-1).ms, 500)
  }
})

test('unknown, errors, wrong id, stale tools, scope and disabled flag pass through', async t => {
  const { run, calls } = harness(t)
  for (const msgs of [[tool('x','a')], [assistant,tool('x','a'),assistant],
    [assistant,{...tool('x','a'),isError:true}], [assistant,tool('x','a'),user('new')],
    [{...assistant,tool_calls:[{id:'y',name:'web_fetch'}]}, {role:'tool',tool_call_id:'x',content:'a'}],
    ...['read','bash','unknown','evil_web_fetch','mcp__web_fetch_fake','mcp__web_fetch__bash'].map(n=>[assistant,tool('x','a',n)])]) {
    assert.equal(await run(msgs), msgs)
  }
  const msgs = [assistant,tool('x','a')]
  assert.equal(await run(msgs,{sessionId:'foreign'}), msgs)
  assert.equal(await run(msgs,{purpose:'summary'}), msgs)
  assert.equal(calls.length, 0)
  const off = harness(t, { postToolRecall:false })
  assert.equal(await off.run(msgs), msgs)
})

test('first-turn ids, duplicate call and fingerprint, budget clamped to two', async t => {
  const { run, inbox, calls } = harness(t, { postToolMaxPerTurn: 99 })
  inbox('链接')
  await run([user('链接')])
  await run([assistant, tool('a','第一篇')])
  assert.deepEqual(calls.at(-1).params.exclude_ids, ['first'])
  await run([assistant, tool('a','改变正文')])
  await run([assistant, tool('b','第一篇')])
  assert.equal(calls.length, 2)
  await run([assistant, tool('c','新内容')])
  assert.deepEqual(calls.at(-1).params.exclude_ids, ['first','b2'])
  await run([assistant, tool('d','第三篇')])
  assert.equal(calls.length, 3)
})

test('one successful append, failed and concurrent calls, stale turn discarded', async t => {
  const { worker, run, inbox } = harness(t)
  const pending = Promise.withResolvers()
  worker.call = async op => op === 'recall_for_tool' ? pending.promise : { context_text:'' }
  const msgs = [assistant,tool('id','旧请求')]
  const stale = run(msgs)
  const concurrent = [assistant,tool('other','并发请求')]
  assert.equal(await run(concurrent), concurrent)
  inbox('新用户')
  pending.resolve(result('late'))
  assert.equal(await stale, msgs)
  for (const [i, bad] of [null, {}, result('x'.repeat(360)), { ...result('x'), recall_ids:['a','b','c'] }].entries()) {
    worker.call = async () => bad
    const m = [assistant,tool('bad'+i,'正文'+i)]
    assert.equal(await run(m), m)
  }
  worker.call = async () => result('ok')
  assert.match((await run(msgs))[1].content, /<心智联想>/)
  assert.equal(await run(concurrent), concurrent)
})

test('hard timeout even without worker timeout support, no sync fallback', async t => {
  const { worker, run } = harness(t)
  worker.call = () => new Promise(() => {})
  const msgs = [assistant,tool('x','页面')]
  const start = Date.now()
  assert.equal(await run(msgs), msgs)
  assert.ok(Date.now() - start < 900)
})

test('abort during a tool lookup releases the turn without forwarding a cancelled stream', async t => {
  const { worker, run } = harness(t)
  const controller = new AbortController()
  worker.call = () => {
    controller.abort()
    return new Promise(() => {})
  }
  const msgs = [assistant,tool('cancel','等待取消')]
  const cancelled = await run(msgs,{signal:controller.signal})
  assert.equal(cancelled,undefined)
  worker.call = async () => result('new')
  assert.match((await run([assistant,tool('retry','下一篇')]))[1].content,/<心智联想>/)
})

test('worker rejection and repeated first-round ids do not consume the budget', async t => {
  const { worker, run, inbox } = harness(t)
  inbox('短链')
  await run([user('短链')])
  worker.call = async () => { throw Error('unavailable') }
  const fail = [assistant,tool('one','失败')]
  assert.equal(await run(fail),fail)
  worker.call = async () => result('first')
  const duplicate = [assistant,tool('two','首轮已注入')]
  assert.equal(await run(duplicate),duplicate)
  let sample
  worker.call = async (_,p) => { sample = p.body; return result('new') }
  const output = await run([assistant,tool('three','正文'.repeat(2000))])
  assert.equal(sample.length,3000)
  assert.match(output[1].content,/<心智联想>/)
})

test('long tool JSON preserves title, escaped text and trailing error status within the wire limit', async t => {
  const { post, calls } = harness(t)
  const text = '一段带"引号"的字幕\n'.repeat(500)
  const source = { bvid: 'BV1Ignored', text, title: '字幕标题' }
  const failed = toolResult(JSON.stringify({ ...source, ok: false }))
  assert.equal(await post({ name: 'bili_subtitle', callId: 'err' }, failed), undefined)
  assert.equal(calls.length, 0)
  await post({ name: 'bili_subtitle', callId: 'ok' }, toolResult(JSON.stringify(source)))
  const { body } = calls[0].params
  assert.ok(body.length <= 3000)
  const sample = JSON.parse(body)
  assert.equal(sample.title, source.title)
  assert.ok(sample.text.length > 1000 && text.startsWith(sample.text))
  assert.equal(sample.bvid, undefined)
})

test('LRU evicts the oldest hash and preserves recently used images', async t => {
  const mock = t.mock.method(globalThis,'fetch',async () => ok())
  const describe = createVisionBridge({visionApiKey:randomUUID()},root)
  const get = i => describe('https://example.invalid/' + i)
  for (let i = 0; i < 32; i++) await get(i)
  await get(0)
  await get(32)
  await get(0)
  assert.equal(mock.mock.callCount(),33)
  await get(1)
  assert.equal(mock.mock.callCount(),34)
})

test('base64 image and six-character caption, synthetic messages and tool steps skipped', async t => {
  const mock = t.mock.method(globalThis,'fetch',async () => ok())
  const { run } = harness(t,{visionApiKey:randomUUID()})
  const block = { type:'base64', base64:'AQID', mimeType:'image/png' }
  const synthetic = [user([block, {type:'text', text:'<system-reminder>'}])]
  assert.equal(await run(synthetic),synthetic)
  const step = [assistant,tool('x','内容','bash'),user([block])]
  assert.equal(await run(step),step)
  assert.equal(mock.mock.callCount(),0)
  const result = await run([user([block,{type:'text',text:'这个还记得吗'}])])
  assert.equal(result[0].content[0],block)
  assert.equal(mock.mock.callCount(),1)
})

test('pure image, original block, summary-only query and unmodified ledger', async t => {
  const mock = t.mock.method(globalThis, 'fetch', async () => ok())
  const { run, inbox, stop, flushWrites, calls } = harness(t, { visionApiKey: randomUUID() })
  const content = [image, { type:'text', text:caption }]
  inbox(content)
  const [a,b] = await Promise.all([run([user(content)]), run([user(content)])])
  assert.equal(mock.mock.callCount(), 1)
  const [url, opts] = mock.mock.calls[0].arguments
  assert.equal(url, 'https://api.deepseek.com/chat/completions')
  const body = JSON.parse(opts.body)
  assert.equal(body.model, 'deepseek-flash')
  assert.equal(body.max_tokens, 80)
  assert.deepEqual(body.messages[0].content[1].image_url, {url:'data:image/png;base64,AQID',detail:'auto'})
  for (const got of [a,b]) {
    assert.equal(got[0].content[0], image)
    assert.equal(got[0].content[1], content[1])
    assert.match(got[0].content.at(-1).text, /^<心智>/)
  }
  assert.deepEqual(calls.map(c=>c.params.user_text), [summary])
  stop()
  await flushWrites()
  assert.equal(calls.at(-1).op, 'record_turn')
  assert.equal(calls.at(-1).params.user_text, caption)
  inbox([image])
  assert.equal((await run([user([image])]))[0].content.length, 2)
  assert.equal(mock.mock.callCount(), 1)
})

test('image_url, local path, QQ wrapper, cache by bytes, custom endpoint', async t => {
  const mock = t.mock.method(globalThis, 'fetch', async () => ok())
  const { run } = harness(t, {visionApiKey:randomUUID(),visionBaseUrl:'https://mock.invalid/',visionModel:'test'})
  const file = join(root,'sample image.png')
  writeFileSync(file, Buffer.from('89504e470d0a1a0a','hex'))
  for (const text of ['（对方发了 1 张图，请看图片）','（对方发来了图片，没有配字）']) {
    const prompt = `【QQ消息】${text}\n本地图片路径：${file}`
    assert.match((await run([user(prompt)]))[0].content, /<心智>/)
  }
  assert.equal(mock.mock.callCount(), 1)
  const [url,opts] = mock.mock.calls[0].arguments
  assert.equal(url,'https://mock.invalid/')
  assert.equal(JSON.parse(opts.body).model,'test')
  const block = {type:'image_url',image_url:{url:'https://example.invalid/photo.png'}}
  assert.equal((await run([user([block])]))[0].content[0],block)
  assert.equal(mock.mock.callCount(), 2)
})

test('long caption uses original query, no image or disabled vision never calls fetch', async t => {
  const mock = t.mock.method(globalThis, 'fetch', async () => ok())
  const { run, calls, inbox } = harness(t, {visionApiKey:randomUUID()})
  const text = '你还记得这是在哪里拍的吗'
  const content = [image, {type:'text',text}]
  inbox(content)
  await run([user(content)])
  await run([user(caption)])
  assert.equal(calls[0].params.user_text, text)
  const off = harness(t, {visionRecallEnabled:false,visionApiKey:randomUUID()})
  await off.run([user([image])])
  assert.equal(mock.mock.callCount(), 0)
})

test('no credentials, timeout/abort, HTTP, parse and network errors fail open', async t => {
  const mock = t.mock.method(globalThis, 'fetch', async () => ok())
  const config = {visionTimeoutMs:40}
  const {run, calls} = harness(t, config)
  const msgs = [user([image])]
  assert.equal(await run(msgs), msgs)
  assert.equal(mock.mock.callCount(),0)
  process.env.DEEPSEEK_API_KEY = randomUUID()
  t.after(() => { delete process.env.DEEPSEEK_API_KEY })
  let signal
  mock.mock.mockImplementation((_,opts) => { signal = opts.signal; return new Promise(()=>{}) })
  assert.equal(await run(msgs),msgs)
  assert.ok(signal.aborted)
  for (const fail of [async()=>new Response(null,{status:500}), async()=>new Response('bad json'),
                      async()=>{ throw Error() }, async()=>Response.json({})]) {
    mock.mock.mockImplementation(fail)
    assert.equal(await run(msgs),msgs)
  }
  assert.equal(calls.length,0)
  assert.equal(mock.mock.callCount(),5)
})

test('dynamic config, environment and scoped temporary YAML with generated mock tokens', async t => {
  const config = {}
  const describe = createVisionBridge(config,root)
  const token = randomUUID()
  const dir = join(root,'.dsh')
  mkdirSync(dir)
  const path = join(dir,'.credentials.yaml')
  const checks = []
  let expected
  t.mock.method(globalThis,'fetch', async (_,opts) => {
    checks.push(opts.headers.Authorization === 'Bearer ' + expected)
    return ok()
  })
  writeFileSync(path,`deepseek:\n  name: test\nother:\n  api_key: ${randomUUID()}`)
  assert.equal(await describe('https://example.invalid/0'),null)
  try {
    for (const field of ['apiKey','api_key']) {
      expected = token
      writeFileSync(path,`providers:\n  deepseek:\n    ${field}: "${token}"`)
      await describe('https://example.invalid/' + field)
    }
    expected = process.env.DEEPSEEK_API_KEY = randomUUID()
    await describe('https://example.invalid/env')
    expected = config.visionApiKey = randomUUID()
    await describe('https://example.invalid/config')
    assert.deepEqual(checks,[true,true,true,true])
  } finally { delete process.env.DEEPSEEK_API_KEY }
})

test('real worker: image and tool separately recall stored facts without modifying the input', async t => {
  t.mock.method(globalThis,'fetch', async () => ok())
  const { worker, run, inbox, post } = harness(t, {visionApiKey:randomUUID()},true)
  await worker.ensureStarted()
  for (const fact of ['Orion 望远镜正在观测木星','Vega 照相机适合拍星空']) {
    assert.ok((await worker.call('commit_belief',{proposition:fact,source_text:fact,quote:fact})).ok)
  }
  inbox([image])
  const got = await run([user([image])])
  assert.match(got[0].content.at(-1).text, /Orion/)
  const more = await run([user([image]),assistant,tool('x','Vega 照相机适合拍星空')])
  assert.match(more[2].content, /<心智联想>[\s\S]*Vega/)
  inbox('查询视频字幕')
  const noise = toolResult('Vega 天文观测、银河系、星球探险、望远镜、星云、宇宙演化、行星轨道')
  assert.equal(await post({ name: 'bili_subtitle', callId: 'noise' }, noise), undefined)
  const input = toolResult('Vega 照相机适合拍星空')
  const native = await post({ name: 'mcp__bili__bili_subtitle', callId: 'x' }, input)
  assert.match(native.content[1].text, /<心智联想>[\s\S]*Vega/)
  assert.equal(input.content.length, 1)
})
