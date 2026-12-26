/**
 * dsh-qingyi-mind —— 基于 QingyiPersonal 内核提取的 DSH Cordis 心智插件。
 *
 * 挂载的四条生命周期：
 *   1. 每轮收到用户消息前（agent/inbox/inserted + session/event）：
 *      调用常驻 Python worker 做 Ripple 涟漪检索 + 承诺/目标注意力（goal_attention）
 *      + 情绪动力学衰减与克制表达门，拼成紧凑 <心智> 块仅追加到本轮用户消息副本；
 *   2. 每轮回合结束时（agent/turn-stopping）：
 *      绝不阻塞 serial 回合关闭，同步摘取本轮问答后通过 setImmediate 投递带外队列，
 *      调用单一写入者 record_turn 落账事件并推进 shadow-v2 情绪；
 *   3. 暴露给助手主动调用的心智工具（mind_tools.js）：
 *      mind_remember / mind_revise / mind_complete / mind_explain / mind_recall；
 *   4. 可选只读可视化面板（viewer_server.js）与严格 Fail-Open 容错。
 */
import { createHash, randomUUID } from 'node:crypto'
import { appendFileSync, statSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { MindWorkerClient } from './client.js'
import { createVisionBridge, imageForRecall } from './vision_bridge.js'
import {
  CONTEXT_SOURCES,
  CORDIS_CONTEXT,
  SILENT_TURN_SOURCES,
  SUMMARY,
  TOPIC_CHANGE,
  anchorsOf,
  cleanInput,
  extractText,
  findRealTrailingUserIndex,
  followupHints,
  hasChildContext,
  isReadTool,
  isSyntheticHarnessText,
  matchesWorkspace,
  metadata,
  normWinPath,
  noteCompression,
  normalize,
  postToolState,
  readToolIndex,
  sessionIdOf,
  stripInjectedTags,
  toolRecallBody,
  trailingImageIndex,
} from './input_helpers.js'
import { registerMindTools } from './mind_tools.js'
import { createViewerLauncher } from './viewer_server.js'

export const name = 'qingyi-mind'

export const inject = { agents: null, sessions: null, timer: null, llm: null }

export function apply(ctx, config) {
  const cfg = normalize(config)
  if (!cfg.enabled) return
  const describeImage = createVisionBridge(config, cfg.scopeCwd)
  const visionInput = (msg, text) => cfg.visionRecallEnabled && cfg.recallBudget > 0 &&
    (!msg?.source?.kind || ['user', 'qq'].includes(msg.source.kind)) && imageForRecall(msg, cleanInput(text))

  const fileLog = (line) => {
    if (!cfg.logFile) return
    try {
      appendFileSync(cfg.logFile, `[${new Date().toISOString()}] ${line}\n`)
    } catch {}
  }

  const log = (level, msg) => {
    fileLog(`[${level}] ${msg}`)
    try {
      const fn = ctx?.logger?.[level] || ctx?.logger?.info
      if (typeof fn === 'function') fn.call(ctx.logger, `[qingyi-mind] ${msg}`)
    } catch {}
  }

  let bound = false
  try { bound = Boolean(cfg.dbPath && cfg.scopeCwd && statSync(cfg.scopeCwd).isDirectory()) } catch {}
  if (!bound) {
    log('warn', '未绑定有效 scopeCwd / dbPath，心智已停用，聊天不受影响。')
    return
  }
  let directory
  if (ctx[CORDIS_CONTEXT]) ctx.inject(['workingDirectory'], scope => {
    directory = scope.workingDirectory
    scope.on('dispose', () => { directory = undefined })
  })
  const changedDirs = new Map()
  function inScope(session, cwd, agent) {
    try {
      const sid = sessionIdOf(session)
      if (cfg.allowedSessions && !cfg.allowedSessions.has(sid)) return false
      if (!matchesWorkspace(session, cwd, agent)) return false
      // Runtime ownership is independent of persisted subagent metadata.
      // DSH 0.2.2 提供 ctx.agents.roots()；DSH 0.3+ 移除 roots()，改用 ctx.agents.list() + header.origin 过滤。
      if (agent && ctx[CORDIS_CONTEXT]) {
        if (typeof ctx.agents?.roots === 'function') {
          if (!ctx.agents.roots().includes(agent)) return false
        } else if (typeof ctx.agents?.list === 'function') {
          if (!ctx.agents.list().includes(agent) || agent.session?.header?.origin === 'subagent') return false
        }
      }
      const current = directory ? directory.get(session) : changedDirs.get(sid) ?? session.cwd ?? cwd
      return typeof current === 'string' && path.isAbsolute(current) && normWinPath(current) === cwd
    } catch { return false }
  }
  log('info', `apply start db=${cfg.dbPath} scope=${cfg.scopeCwd || 'disabled'} tailInject=${cfg.injectIntoUserTail}`)

  const worker = new MindWorkerClient({
    pythonPath: cfg.pythonPath,
    workerPath: cfg.workerPath,
    dbPath: cfg.dbPath,
    sessionScope: cfg.sessionScope,
    defaultTimeoutMs: cfg.recallTimeoutMs,
    // stderr 和非协议输出可能包含正文或堆栈。
    onLog: (level, msg) => log(level, msg.startsWith('worker_exited') ? msg : 'worker diagnostic'),
  })

  // 第一次可信请求才启动 worker。没有匹配会话时不会打开数据库。
  log('info', '等待匹配工作区的主会话，首次请求时启动心智引擎。')
  /** 每个会话最近的明确话题、本轮文本和预取结果。 */
  const turnBuffers = new Map() // sid -> { lastUserText, lastAssistantText, turnSeq, request }
  const mountedAgents = new Map() // agent -> { offs }
  // --once 兜底不共享常驻 worker 的内存；两条通道共享首轮状态，避免落账前再次续接。
  const preparedSessions = new Set()
  function markPrepared(sid) {
    preparedSessions.add(sid)
    if (preparedSessions.size > 500) preparedSessions.delete(preparedSessions.values().next().value)
  }
  let beliefGeneration = 0

  function contextParams(text, sid, consumeHandoff = false) {
    return {
      user_text: text,
      query_hints: followupHints(turnBuffers.get(sid), text),
      compressed: Boolean(turnBuffers.get(sid)?.compressed),
      request_turn: turnBuffers.get(sid)?.turnId,
      session_scope: cfg.sessionScope,
      session_id: sid || undefined,
      consume_handoff: consumeHandoff,
      handoff_turns: preparedSessions.has(sid) ? 0 : cfg.handoffTurns,
      handoff_chars: cfg.handoffChars,
      user_received_at: turnBuffers.get(sid)?.lastUserText ? turnBuffers.get(sid).receivedAt : undefined,
      recall_budget: cfg.recallBudget,
      same_session_exclude_recent_turns: cfg.sameSessionExcludeRecentTurns,
      attention_budget: cfg.attentionBudget,
      max_chars: cfg.maxChars,
      include_emotion: cfg.includeEmotion,
    }
  }

  function invalidateBeliefContext() {
    beliefGeneration++
    for (const buf of turnBuffers.values()) {
      buf.request = null
    }
  }
  const CACHE_TTL_MS = 120_000

  const chinaDay = ms => Math.floor((ms + 8 * 3600000) / 86400000)

  // 每个有界 turn buffer 只保留当前请求，Promise 与缓存结果共用同一身份。
  function sameRequest(req, buf, text) {
    return req && req.text === text && req.turnId === buf.turnId &&
      req.day === chinaDay(Date.now()) && req.generation === beliefGeneration &&
      (!req.finishedAt || Date.now() - req.finishedAt <= CACHE_TTL_MS)
  }

  function isCurrent(req) {
    const buf = turnBuffers.get(req.sid)
    return buf?.request === req && sessionIdOf(req.agent.session) === req.sid && sameRequest(req, buf, req.text) &&
      inScope(req.agent.session, cfg.scopeCwd, req.agent)
  }

  function prepareSyncFallback({ text, sid, id }) {
    try {
      const t0 = Date.now()
      const payload = JSON.stringify({
        id: 'sync_once',
        op: 'prepare_context',
        params: contextParams(text, sid),
      })
      const raw = execFileSync(
        cfg.pythonPath,
        ['-u', cfg.workerPath, '--db', cfg.dbPath, '--scope', cfg.sessionScope, '--once', '-'],
        {
          input: payload,
          encoding: 'utf8',
          timeout: cfg.syncFallbackTimeoutMs,
          windowsHide: true,
          stdio: ['pipe', 'pipe', 'ignore'],
          env: {
            ...process.env,
            PYTHONUTF8: '1',
            PYTHONIOENCODING: 'utf-8',
          },
        },
      )
      const lines = String(raw || '')
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean)
      for (let i = lines.length - 1; i >= 0; i--) {
        try {
          const obj = JSON.parse(lines[i])
          if (obj?.ok && obj.result?.ok !== false && typeof obj.result?.context_text === 'string') {
            const ctxText = String(obj.result.context_text || '').trim()
            log('info', `sync fallback ok rid=${id} ms=${Date.now() - t0} len=${ctxText.length}`)
            return obj.result
          }
        } catch {}
      }
    } catch {
      log('warn', `sync fallback failed rid=${id}`)
    }
    return null
  }

  const MAX_TURN_BUFFERS = 128

  function bufOf(sid) {
    let b = turnBuffers.get(sid)
    if (!b) {
      b = {
        lastUserText: '',
        lastAssistantText: '',
        turnSeq: 0,
        postTool: postToolState(),
        request: null,
        skipRecordTurn: false,
      }
      turnBuffers.set(sid, b)
      while (turnBuffers.size > MAX_TURN_BUFFERS) {
        const firstSid = turnBuffers.keys().next().value
        if (firstSid !== undefined) turnBuffers.delete(firstSid)
      }
    }
    return b
  }

  function beginUserTurn(sid, buf, text) {
    buf.skipRecordTurn = false
    if (buf.turnId && stripInjectedTags(buf.lastUserText) === stripInjectedTags(text)) return // inbox 和 session/event 可能重复到达
    buf.postTool = postToolState()
    if (buf.lastUserText) buf.previous = undefined
    buf.turnSeq++
    buf.turnId = sid.slice(0, 80) + ':' + buf.turnSeq + ':' + randomUUID()
    buf.receivedAt = Date.now() / 1000
    buf.prewrite = null
    buf.lastUserText = text
    buf.lastAssistantText = ''
  }

  // 工具参数不是证据。仅预写当前可信会话经消息钩子验证的原文。
  async function ensureUserEvent(args, context) {
    const session = context?.session || context?.agent?.session
    const sid = sessionIdOf(session) || context?.sessionId
    if (!sid || !scopedAgent(sid, context)) throw new Error('session unavailable')
    const id = sid
    const buf = turnBuffers.get(id)
    if (!buf?.lastUserText || buf.skipRecordTurn) return
    const turnId = buf.turnId
    if (!buf.prewrite) {
      buf.prewrite = worker.call('record_turn', {
        user_text: buf.lastUserText, turn_id: turnId, session_id: id,
        session_scope: cfg.sessionScope, prewrite_only: true, user_received_at: buf.receivedAt,
      }, cfg.writeTimeoutMs).then(res => {
        if (!res?.ok || (!res.user_event_id && !res.skipped)) throw new Error('本轮原话落账失败')
      }).catch(err => {
        if (buf.turnId === turnId) buf.prewrite = null
        throw err
      })
    }
    await buf.prewrite
  }

  function createRequest(agent, text, buf) {
    const req = {
      agent, sid: sessionIdOf(agent.session), text, turnId: buf.turnId,
      day: chinaDay(Date.now()), generation: beliefGeneration,
      id: randomUUID(), startedAt: Date.now(),
    }
    buf.request = req
    return req
  }

  async function prepare(req) {
    const { agent, sid, text, id } = req
    let res
    try {
      res = await worker.call('prepare_context', contextParams(text, sid), cfg.recallTimeoutMs)
      if (res?.ok === false || typeof res?.context_text !== 'string') throw new Error('invalid_result')
    } catch (err) {
      if (!isCurrent(req)) return
      req.finishedAt = Date.now()
      // 超时请求可能仍在执行，不能重跑并再次阻塞首块。
      req.canFallback = !/^worker_(?:startup_)?timeout/.test(err?.message || '')
      log('warn', `prepare_context failed rid=${id} chars=${text.length} ms=${req.finishedAt - req.startedAt}`)
      return
    }

    if (!isCurrent(req)) return
    req.finishedAt = Date.now()
    if (res.session_handoff && preparedSessions.has(sid)) return
    req.result = res
    const ctxText = res.context_text.trim()
    log('info', `prepare_context ok rid=${id} chars=${text.length} len=${ctxText.length} ms=${req.finishedAt - req.startedAt}`)
  }

  function refreshContextFor(agent, userText) {
    if (!inScope(agent?.session, cfg.scopeCwd, agent)) return
    const text = stripInjectedTags(userText)
    if (!text) return
    const buf = bufOf(sessionIdOf(agent.session))
    if (sameRequest(buf.request, buf, text)) return buf.request.promise
    const req = createRequest(agent, text, buf)
    req.promise = prepare(req)
    return req.promise
  }

  // 带外写队列：绝不阻塞 agent/turn-stopping
  const writeQueue = []
  let drainPromise = null
  let disposing = false
  function drainWrites() {
    if (drainPromise) return drainPromise
    drainPromise = Promise.resolve().then(async () => {
      while (writeQueue.length > 0) {
        const job = writeQueue.shift()
        try {
          const r = await worker.call('record_turn', job, cfg.writeTimeoutMs)
          if (!r?.ok) {
            log('warn', 'record_turn failed')
            continue
          }
          log('info', `record_turn ok rid=${job.turn_id.split(':').at(-1)} emotion=${r?.emotion?.rule || 'none'}`)
        } catch (err) {
          log('warn', 'record_turn failed')
        }
      }
    }).finally(() => { drainPromise = null })
    return drainPromise
  }

  function enqueueTurnRecord(job) {
    if (disposing) return
    writeQueue.push(job)
    setImmediate(() => void drainWrites())
  }

  function skipTurn(buf) {
    buf.postTool = postToolState()
    buf.turnId = undefined
    buf.request = null
    buf.skipRecordTurn = true
    buf.previous = undefined
    buf.lastUserText = ''
    buf.lastAssistantText = ''
  }

  // 本地与全局回调使用相同的来源检查，命中同一轮时共用预取。
  function onInbox(agent, payload) {
    try {
      const msg = payload?.message ?? payload
      if (!inScope(agent?.session, cfg.scopeCwd, agent) || hasChildContext(payload) || hasChildContext(msg)) return
      if (payload?.agent && sessionIdOf(payload.agent.session) !== sessionIdOf(agent.session)) return
      if (!mountedAgents.has(agent)) mountAgent(agent)
      const src = String(msg?.source?.kind ?? '')
      const sid = sessionIdOf(agent.session)
      if (src === 'compact-checkpoint') return noteCompression(bufOf(sid))
      if (SILENT_TURN_SOURCES.has(src)) return skipTurn(bufOf(sid))
      if ((src && !['user', 'qq'].includes(src)) || CONTEXT_SOURCES.has(src) || (msg?.role && msg.role !== 'user')) return
      const txt = extractText(msg)
      const image = visionInput(msg, txt)
      if ((!txt && !image) || isSyntheticHarnessText(cleanInput(txt))) return
      beginUserTurn(sid, bufOf(sid), txt)
      if (!image) void refreshContextFor(agent, txt)
    } catch {}
  }

  function mountAgent(agent) {
    if (!agent || mountedAgents.has(agent)) return
    if (!inScope(agent.session, cfg.scopeCwd, agent)) return
    const offs = []
    mountedAgents.set(agent, { offs })

    const sid = sessionIdOf(agent.session)
    const agentCtx = agent.ctx
    if (ctx[CORDIS_CONTEXT] && agentCtx?.[CORDIS_CONTEXT]) {
      try { offs.push(registerTools(agentCtx, agent)) }
      catch { log('warn', 'agent tools unavailable') }
    }

    if (agentCtx && typeof agentCtx.on === 'function') {
      try {
        offs.push(agentCtx.on('agent/inbox/inserted', payload => onInbox(agent, payload)))
      } catch {}

      try {
        offs.push(
          agentCtx.on('agent/turn-stopping', (payload) => {
            try {
              if (!inScope(agent.session, cfg.scopeCwd, agent) || hasChildContext(payload) ||
                  (payload?.agent && payload.agent !== agent)) return
              const buf = bufOf(sid)
              buf.request = null
              buf.postTool = postToolState()
              buf.compressed = false
              if (buf.skipRecordTurn) {
                buf.skipRecordTurn = false
                buf.lastUserText = ''
                buf.lastAssistantText = ''
                return
              }
              const u = buf.lastUserText
              const a = buf.lastAssistantText
              const turnId = buf.turnId || randomUUID()
              buf.turnId = undefined
              if ((u || a) && sessionIdOf(agent.session)) markPrepared(sid)
              if (!u && !a) return
              const receivedAt = buf.receivedAt
              if (u) {
                const q = cleanInput(u)
                const anchors = anchorsOf(q)
                // 仅明确提及才更新时间和轮次，补全出的主语不滚动续期。
                if (anchors.length) buf.previous = { at: receivedAt, turnId, seq: buf.turnSeq, anchors }
                else if (TOPIC_CHANGE.test(q)) buf.previous = undefined
              }
              buf.receivedAt = undefined
              buf.lastUserText = ''
              buf.lastAssistantText = ''
              enqueueTurnRecord({
                user_text: u,
                assistant_text: a,
                session_scope: cfg.sessionScope,
                session_id: sid,
                turn_id: turnId,
                user_received_at: receivedAt,
                source: 'dsh_chat',
              })
            } catch {}
          }),
        )
      } catch {}
    }

    // 主窗口挂载并通过 scopeCwd / 非子代理隔离校验后，静默预热常驻 Python worker，
    // 消除重启后第一句 2.5s 冷启动超时（未匹配工作区或子代理绝不触达此处）。
    void worker.ensureStarted().catch(() => {})
  }

  function unmountAgent(agent) {
    const entry = mountedAgents.get(agent)
    if (!entry) return
    for (const off of entry.offs) {
      try {
        if (typeof off === 'function') off()
        else if (typeof off?.dispose === 'function') off.dispose()
      } catch {}
    }
    mountedAgents.delete(agent)
    const sid = sessionIdOf(agent?.session) || String(agent?.id || '')
    if (sid) {
      let stillUsed = false
      for (const other of mountedAgents.keys()) {
        const otherSid = sessionIdOf(other?.session) || String(other?.id || '')
        if (otherSid === sid) {
          stillUsed = true
          break
        }
      }
      if (!stillUsed) {
        const buf = turnBuffers.get(sid)
        if (buf) buf.request = null
        changedDirs.delete(sid)
        turnBuffers.delete(sid)
      }
    }
  }

  // 1) 挂现有 agent + 监听后续新建/销毁
  try {
    const agentsSvc = typeof ctx?.get === 'function' ? ctx.get('agents') : ctx?.agents
    if (agentsSvc && typeof agentsSvc.list === 'function') {
      for (const a of agentsSvc.list() || []) mountAgent(a)
    }
  } catch {}

  try {
    ctx.on('agent/created', (payload) => {
      try {
        if (!hasChildContext(payload)) mountAgent(payload?.agent ?? payload)
      } catch {
        // 这是串行创建钩子，异常会让 DSH 回滚整个会话。
        log('warn', 'agent/created mount skipped')
      }
    })
  } catch {}

  try {
    ctx.on('agent/disposed', (payload) => {
      const agent = payload?.agent ?? payload
      unmountAgent(agent)
    })
  } catch {}

  // 2) 全局 inbox 兜底 + session/event 捕获助手回复原文
  try {
    ctx.on('agent/inbox/inserted', payload => onInbox(payload?.agent, payload))
  } catch {}

  try {
    ctx.on('session/event', (session, event) => {
      try {
        const id = sessionIdOf(session)
        if (event?.type === 'working-directory/change' && id && matchesWorkspace(session, cfg.scopeCwd)) {
          changedDirs.set(id, event.data?.cwd || '')
          if (!inScope(session, cfg.scopeCwd)) turnBuffers.delete(id)
          return
        }
        if (event?.type === 'compaction/end' && !event.data?.error && scopedAgent(id, { session })) {
          noteCompression(bufOf(id))
          return
        }
        if (event?.type !== 'user/message' && event?.type !== 'assistant/message') return
        if (hasChildContext(event) || hasChildContext(event.data) || hasChildContext(event.data?.message)) return
        const sid = sessionIdOf(session)
        if (!session || !scopedAgent(sid, { session })) return
        const buf = bufOf(sid)
        if (event?.type === 'user/message') {
          const srcKind = String(event.data?.source?.kind ?? '')
          if (SILENT_TURN_SOURCES.has(srcKind)) return skipTurn(buf)
          if (srcKind && srcKind !== 'user' && srcKind !== 'qq') return
          const txt = extractText(event.data)
          if ((!txt && !visionInput(event.data, txt)) || isSyntheticHarnessText(cleanInput(txt))) return
          beginUserTurn(sid, buf, txt)
        } else if (event?.type === 'assistant/message') {
          if (buf.skipRecordTurn) return
          const txt = extractText(event.data?.message || event.data)
          if (txt) buf.lastAssistantText = txt
        }
      } catch {}
    })
  } catch {}

  // sessionId 必须能独立解析到目标窗口，不能借用其它已挂载的 agent。
  function scopedAgent(sid, context) {
    if (!sid || hasChildContext(context)) return null
    if (context?.agent && sessionIdOf(context.agent.session) !== sid) return null
    if (context?.agent && context?.session && context.agent.session !== context.session) return null
    const explicit = context?.session ?? context?.agent?.session
    if (explicit && (sessionIdOf(explicit) !== sid || !inScope(explicit, cfg.scopeCwd))) return null
    for (const agent of mountedAgents.keys()) {
      if (sessionIdOf(agent.session) !== sid) continue
      if (context?.agent && context.agent !== agent) return null
      return inScope(agent.session, cfg.scopeCwd, agent) ? agent : null
    }
    try {
      const agents = typeof ctx.get === 'function' ? ctx.get('agents') : ctx.agents
      for (const agent of agents?.list?.() || []) {
        if (sessionIdOf(agent.session) !== sid) continue
        if ((context?.agent && context.agent !== agent) || !inScope(agent.session, cfg.scopeCwd, agent)) return null
        mountAgent(agent)
        return agent
      }
    } catch {}
    return null
  }

  // 两个入口在同一轮内共用查询占用、去重和预算。流入口直到首次迭代才占用。
  const postToolEnabled = cfg.postToolRecall && cfg.postToolMaxPerTurn > 0 && cfg.recallBudget > 0
  function prepareToolRecall(agent, sid, context, target, id) {
    if (target.isError || target.error || target.status === 'error' || hasChildContext(target) ||
        !(typeof target.content === 'string' || Array.isArray(target.content))) return
    const buf = bufOf(sid)
    const state = buf.postTool
    const generation = beliefGeneration
    const valid = () => turnBuffers.get(sid) === buf && buf.postTool === state &&
      generation === beliefGeneration && !buf.skipRecordTurn && !context.signal?.aborted &&
      scopedAgent(sid, context) === agent && state.count < cfg.postToolMaxPerTurn
    if (!valid() || state.busy) return
    const text = extractText(target)
    if (!text || text.includes('<心智联想>')) return
    const body = toolRecallBody(text)
    if (!body) return
    const hash = createHash('sha256').update(text).digest('hex')
    const duplicate = () => (id && state.calls.has(id)) || state.hashes.has(hash)
    if (duplicate()) return

    return async function recall(append) {
      if (!valid() || state.busy || duplicate()) return
      state.busy = true
      if (id) state.calls.add(id)
      state.hashes.add(hash)
      let timer, cancel
      try {
        // 客户端内部超时从启动后才开始计时，这里同时限制冷启动和无响应的 worker。
        const result = await Promise.race([
          new Promise(resolve => {
            cancel = () => resolve(null)
            timer = setTimeout(cancel, 500)
            context.signal?.addEventListener?.('abort', cancel, { once: true })
          }),
          worker.call('recall_for_tool', {
            body, session_id: sid, exclude_ids: [...state.ids],
          }, 500),
        ])
        const ids = result?.recall_ids
        const block = result?.context_text
        if (!valid() || result?.ok === false || !Array.isArray(ids) || !ids.length || ids.length > 2 ||
            new Set(ids).size !== ids.length ||
            ids.some(id => typeof id !== 'string' || !id.trim() || state.ids.has(id)) ||
            typeof block !== 'string' || Buffer.byteLength(block, 'utf8') > 700 || [...block].length > 350 ||
            !/^<心智联想>\r?\n?[^<>\r\n]+(?:\r?\n[^<>\r\n]+)?\r?\n?<\/心智联想>$/.test(block)) return
        const output = append(block, ids)
        if (!output) return
        state.count++
        for (const id of ids) state.ids.add(id)
        return output
      } catch {
        // 工具结果永不走同步兜底，也不记录原文或错误明细。
      } finally {
        state.busy = false
        clearTimeout(timer)
        context.signal?.removeEventListener?.('abort', cancel)
      }
    }
  }

  try {
    ctx.on('tools/post-execute', async function (exec, result, next) {
      const decision = await next()
      try {
        const toolName = exec?.name
        if (!postToolEnabled || decision?.kind === 'block' || decision?.value !== undefined ||
            !isReadTool(toolName) || result?.isError || exec.signal?.aborted ||
            !exec.agent || hasChildContext(exec) || hasChildContext(result)) return decision
        const content = decision?.content ?? result?.content
        if (!Array.isArray(content)) return decision

        // 桥接调用可能只携带 agent.id，只允许解析到已挂载的主会话。
        let agent = exec.agent
        if (!agent.session && typeof agent.id === 'string' && agent.id) {
          agent = [...mountedAgents.keys()].find(a => (a.id ?? sessionIdOf(a.session)) === exec.agent.id)
        }
        const sid = sessionIdOf(agent?.session)
        const context = agent === exec.agent ? exec : { agent, session: exec.session, signal: exec.signal }
        if (!agent || scopedAgent(sid, context) !== agent) return decision
        const start = Date.now()
        const recall = prepareToolRecall(agent, sid, context, { content }, exec.callId ?? exec.id)
        if (!recall) return decision
        const accepted = await recall((block, ids) => {
          const nextContent = [...content, { type: 'text', text: block }]
          const output = { ...(decision || {}), kind: 'accept', content: nextContent }
          delete output.value
          log('info', `tools/post-execute recalled tool=${toolName} ids=${ids.length} ms=${Date.now() - start}`)
          return output
        })
        return accepted ?? decision
      } catch {
        return decision
      }
    })
  } catch {
    log('warn', 'tools/post-execute hook skipped')
  }

  // 2.5) 只改请求副本。监听器同步返回 AsyncIterable，未命中时在首次迭代等待。
  if (cfg.injectIntoUserTail) {
    const clonedOptions = new WeakSet()

    function afterTool(index, agent, sid, runtime, options, next) {
      const target = options.messages[index]
      const recall = prepareToolRecall(agent, sid, options, target, target.tool_call_id || target.toolCallId)
      if (!recall) return next()
      return (async function* () {
        const stream = await recall(block => {
          const content = Array.isArray(target.content)
            ? [...target.content, { type: 'text', text: block }]
            : `${target.content}\n\n${block}`
          const copy = { ...options, messages: options.messages.slice() }
          copy.messages[index] = { ...target, content }
          clonedOptions.add(copy)
          try { return runtime.stream(copy) }
          catch { clonedOptions.delete(copy) }
        })
        if (!options.signal?.aborted) yield* (stream ?? next())
      })()
    }

    try {
      ctx.on('llm/stream', function (options, next) {
        if (!options || typeof options !== 'object') return next()
        if (clonedOptions.has(options)) return next()
        if (options.purpose !== undefined) return next()

        const runtime = this && typeof this.stream === 'function' ? this : null
        if (!runtime) return next()
        const sid = typeof options.sessionId === 'string' ? options.sessionId.trim() : ''
        const agent = scopedAgent(sid, options)
        if (!agent || hasChildContext(runtime) || options.signal?.aborted) return next()

        const messages = options.messages
        if (!Array.isArray(messages) || messages.length === 0) return next()

        if (postToolEnabled) {
          const index = readToolIndex(messages)
          if (index >= 0) return afterTool(index, agent, sid, runtime, options, next)
        }
        const textIdx = findRealTrailingUserIndex(messages)
        const targetIdx = cfg.visionRecallEnabled ? trailingImageIndex(messages, textIdx) : textIdx
        if (targetIdx < 0) return next()
        const targetMsg = messages[targetIdx]

        const rawUserText = extractText(targetMsg)
        if (isSyntheticHarnessText(cleanInput(rawUserText))) return next()

        const image = visionInput(targetMsg, rawUserText)
        const cleanText = stripInjectedTags(rawUserText)
        if (!cleanText && !image) return next()

        if (hasChildContext(targetMsg)) return next()
        const buf = bufOf(sid)
        const header = messages.findLast((m, i) => i < targetIdx && (
          m?.source?.kind === 'compact-checkpoint' ||
          (['user','system','developer'].includes(m?.role) && SUMMARY.test(extractText(m)))))
        const marker = header && (header.source?.compactionId || extractText(header).slice(0, 160))
        if ((buf.historyCount >= 6 && messages.length * 2 <= buf.historyCount) ||
            (buf.historyCount !== undefined && marker && marker !== buf.summaryMarker)) noteCompression(buf)
        buf.historyCount = messages.length
        buf.summaryMarker = marker
        const { turnId } = buf
        const generation = beliefGeneration
        const start = Date.now()
        const valid = () => turnBuffers.get(sid) === buf && buf.turnId === turnId &&
          !buf.skipRecordTurn && generation === beliefGeneration && chinaDay(start) === chinaDay(Date.now()) &&
          !options.signal?.aborted && inScope(agent.session, cfg.scopeCwd, agent) && !hasChildContext(options)

        function forward(req, cache) {
          if (!valid() || !isCurrent(req)) return next()
          if (req.canFallback && cfg.allowSyncFallback) {
            req.canFallback = false
            req.result = prepareSyncFallback(req)
            if (!valid()) return next()
          }
          const res = req.result
          const ctxText = res?.context_text?.trim()
          log('info', `llm/stream rid=${req.id} chars=${cleanText.length} cache=${cache} ms=${Date.now() - start}`)
          if (!ctxText || (res.session_handoff && preparedSessions.has(sid))) return next()

          const stripOld = text => text.replace(/<心智>[\s\S]*?<\/心智>/g, '').trimEnd()
          let content
          if (Array.isArray(targetMsg.content)) {
            const blocks = targetMsg.content.map(b => {
              if (typeof b === 'string') return b.includes('<心智>') ? stripOld(b) : b
              return b?.type === 'text' && b.text?.includes('<心智>') ? {...b, text:stripOld(b.text)} : b
            }).filter(b => b !== '' && !(b?.type === 'text' && !b.text))
            content = [...blocks, { type: 'text', text: ctxText }]
          } else if (typeof targetMsg.content === 'string') {
            content = `${rawUserText.includes('<心智>') ? stripOld(targetMsg.content) : targetMsg.content}\n\n${ctxText}`
          } else return next()

          const copy = { ...options, messages: messages.slice() }
          copy.messages[targetIdx] = { ...targetMsg, content }
          clonedOptions.add(copy)
          try {
            const stream = runtime.stream(copy)
            markPrepared(sid)
            req.injected = true
            if (Array.isArray(res.recall_ids)) {
              for (const id of res.recall_ids) buf.postTool.ids.add(id)
            }
            log('info', `llm/stream tail-injected rid=${req.id} len=${ctxText.length}`)
            return stream
          } catch {
            clonedOptions.delete(copy)
            log('warn', `llm/stream re-enter failed rid=${req.id}`)
            return next()
          }
        }

        const original = buf.request
        if (image) {
          return (async function* () {
            if (!valid()) return yield* next()
            const summary = await describeImage(image, options.signal)
            if (options.signal?.aborted) return
            if (!summary || !valid() || (buf.request !== original && !sameRequest(buf.request, buf, summary))) {
              return yield* next()
            }
            // 摘要仅作为检索词。buf.lastUserText 和图片块保持原样。
            const promise = refreshContextFor(agent, summary)
            const req = buf.request
            await promise
            if (options.signal?.aborted) return
            if (!req?.result) return yield* next()
            yield* forward(req, 'vision')
          })()
        }
        if (!cleanText) return next()
        const cached = sameRequest(original, buf, cleanText) ? original : null
        if (cached?.result) return forward(cached, 'hit')
        if (!cfg.reuseAsyncContext) {
          if (!cfg.allowSyncFallback || !valid()) return next()
          const req = createRequest(agent, cleanText, buf)
          req.canFallback = true
          req.finishedAt = Date.now()
          return forward(req, 'miss:rollback')
        }

        return (async function* () {
          const { signal } = options
          if (signal?.aborted) return
          const pending = sameRequest(buf.request, buf, cleanText)
          if (!valid() || (buf.request !== original && !pending)) return yield* next()
          const cache = !pending ? 'miss:no-prefetch' : buf.request.finishedAt ? 'miss:unavailable' : 'miss:inflight'
          const promise = pending ? buf.request.promise : refreshContextFor(agent, cleanText)
          const req = buf.request
          if (signal?.addEventListener) {
            let cancel
            const aborted = new Promise(resolve => { cancel = resolve })
            signal.addEventListener('abort', cancel, { once: true })
            try { await Promise.race([promise, aborted]) }
            finally { signal.removeEventListener('abort', cancel) }
            if (signal.aborted) return
          } else await promise
          // 仅转发一次。流开始后的错误、return() 与取消均交给底层迭代器。
          yield* forward(req, cache)
        })()
      })
    } catch (err) {
      log('warn', 'llm/stream hook skipped')
    }
  }

  // 3) 注册心智工具给助手主动调用
  function registerTools(owner, boundAgent) {
    return registerMindTools(owner, boundAgent, {
      cfg,
      worker,
      scopedAgent,
      ensureUserEvent,
      invalidateBeliefContext,
      turnBuffers,
      isCurrent,
    })
  }
  // 非 Cordis 适配器仍需执行相同的步骤准入与调用校验。
  if (!ctx[CORDIS_CONTEXT] && typeof ctx.inject === 'function') registerTools(ctx)

  // 4) 可选只读可视化面板（v4 Bento 前端）
  const viewerLauncher = cfg.viewerEnabled
    ? createViewerLauncher({
        pythonPath: cfg.pythonPath,
        viewerPath: cfg.viewerPath,
        dbPath: cfg.dbPath,
        sessionScope: cfg.sessionScope,
        port: cfg.viewerPort,
        mode: cfg.viewerMode,
        onLog: log,
      })
    : null
  if (viewerLauncher) viewerLauncher.start()

  // 5) 卸载清理
  try {
    ctx.on('dispose', async () => {
      disposing = true
      for (const agent of [...mountedAgents.keys()]) unmountAgent(agent)
      if (viewerLauncher) viewerLauncher.stop()
      let timer
      try {
        await Promise.race([
          drainWrites(),
          new Promise(resolve => { timer = setTimeout(resolve, cfg.writeTimeoutMs) }),
        ])
      } finally {
        clearTimeout(timer)
        if (writeQueue.length) {
          log('warn', `record_turn drain timed out, pending=${writeQueue.length}`)
          writeQueue.length = 0
        }
        await worker.stop()
      }
    })
  } catch {}

  // 返回测试句柄（不影响 Cordis，方便 E2E 脚本直接测内部 worker 与延迟）
  return { worker, viewer: viewerLauncher, refreshContextFor, flushWrites: drainWrites }
}
