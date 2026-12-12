/**
 * dsh-qingyi-mind —— 基于 QingyiPersonal 内核提取的 DSH Cordis 心智插件。
 *
 * 挂载的四条生命周期：
 *   1. 每轮收到用户消息前（agent/inbox/inserted + session/event）：
 *      调用常驻 Python worker 做 Ripple 涟漪检索 + 承诺/目标注意力（goal_attention）
 *      + 情绪动力学衰减与克制表达门，拼成紧凑 <心智> 块挂进 systemPrompt.context()；
 *   2. 每轮回合结束时（agent/turn-stopping）：
 *      绝不阻塞 serial 回合关闭，同步摘取本轮问答后通过 setImmediate 投递带外队列，
 *      调用单一写入者 record_turn 落账事件并推进 shadow-v2 情绪；
 *   3. 暴露给 Agent 主动调用的 4 个干净工具（ctx.inject(['tools'])）：
 *      - mind_remember：经单一写入者记一条承诺、目标或信念
 *      - mind_complete：完成或取消一条承诺/目标
 *      - mind_explain：查某条记忆/信念的完整因果证据链
 *      - mind_recall：主动 Ripple 涟漪检索 + 查看未完成承诺
 *   4. 严格容错（Fail-Open）：
 *      worker 挂了、超时或返回异常时，只记日志并退化为空上下文，绝不影响正常聊天。
 */
import { appendFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { MindWorkerClient } from './client.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const name = 'qingyi-mind'

export const inject = { systemPrompt: null, agents: null, sessions: null, timer: null, llm: null }

const CONTEXT_SOURCES = new Set(['system', 'plugin', 'compaction', 'context', 'tool', 'idle-wake-fact'])
const SILENT_TURN_SOURCES = new Set(['idle-wake-fact'])

const DEFAULTS = {
  enabled: true,
  pythonPath: process.platform === 'win32' ? 'python' : 'python3',
  workerPath: path.resolve(__dirname, 'engine', 'worker.py'),
  dbPath: process.env.MIND_DB_PATH || path.resolve(__dirname, 'data', 'mind.sqlite'),
  scopeCwd: '',
  sessionScope: 'private:default',
  recallBudget: 4,
  attentionBudget: 4,
  maxChars: 1500,
  includeEmotion: true,
  injectIntoUserTail: true,
  logFile: '',
  recallTimeoutMs: 2500,
  syncFallbackTimeoutMs: 3000,
  writeTimeoutMs: 2500,
  order: 902,
}

function normWinPath(p) {
  const s = String(p || '').trim()
  if (!s) return ''
  const resolved = path.resolve(s).replace(/[\\/]+$/, '')
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved
}

function num(v, fallback, min, max) {
  const n = Number(v)
  if (!Number.isFinite(n)) return fallback
  return Math.min(max, Math.max(min, n))
}

function normalize(config) {
  const c = config && typeof config === 'object' ? config : {}
  const str = (v, d) => (typeof v === 'string' && v.trim() ? v.trim() : d)
  const rawScopeCwd = typeof c.scopeCwd === 'string' ? c.scopeCwd.trim() : DEFAULTS.scopeCwd
  return {
    enabled: c.enabled !== false,
    pythonPath: str(c.pythonPath, DEFAULTS.pythonPath),
    workerPath: path.resolve(str(c.workerPath, DEFAULTS.workerPath)),
    dbPath: path.resolve(str(c.dbPath, DEFAULTS.dbPath)),
    scopeCwd: rawScopeCwd ? normWinPath(rawScopeCwd) : '',
    sessionScope: str(c.sessionScope, DEFAULTS.sessionScope),
    recallBudget: num(c.recallBudget, DEFAULTS.recallBudget, 0, 10),
    attentionBudget: num(c.attentionBudget, DEFAULTS.attentionBudget, 0, 10),
    maxChars: num(c.maxChars, DEFAULTS.maxChars, 200, 6000),
    includeEmotion: c.includeEmotion !== false,
    injectIntoUserTail: c.injectIntoUserTail !== false,
    logFile: typeof c.logFile === 'string' ? c.logFile.trim() : DEFAULTS.logFile,
    recallTimeoutMs: num(c.recallTimeoutMs, DEFAULTS.recallTimeoutMs, 100, 5000),
    syncFallbackTimeoutMs: num(c.syncFallbackTimeoutMs, DEFAULTS.syncFallbackTimeoutMs, 200, 5000),
    writeTimeoutMs: num(c.writeTimeoutMs, DEFAULTS.writeTimeoutMs, 300, 10000),
    order: num(c.order, DEFAULTS.order, 0, 9999),
  }
}

function stripInjectedTags(text) {
  return String(text || '')
    .replace(/<tail-note>[\s\S]*?<\/tail-note>/gi, ' ')
    .replace(/<心智>[\s\S]*?<\/心智>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

const EXTRA_HARNESS_PREFIXES = String(process.env.QINGYI_EXTRA_NOISE_PREFIXES || '')
  .split(/[\r\n,;]+/)
  .map((s) => s.trim())
  .filter(Boolean)

/** 跳过 DSH 塞在末尾的系统遥测/提醒/调度/子代理回报壳，定位真正的真人 user 消息 */
function isSyntheticHarnessText(text) {
  const t = String(text || '').trimStart()
  if (
    t.startsWith('Time sampled while preparing') ||
    t.startsWith('<system-reminder>') ||
    t.startsWith('Current runtime context') ||
    t.startsWith('[model changed:') ||
    t.startsWith('[conversation so far]') ||
    t.startsWith('<goal_complete>') ||
    t.startsWith('A skill is a reusable set of task-specific instructions') ||
    t.startsWith('【自己醒的】') ||
    t.startsWith('【后台事实表巡检】') ||
    t.startsWith('【小脑刚瞄了一眼电脑屏幕】') ||
    t.startsWith('【状态判断') ||
    t.startsWith('[CURRENT REQUEST') ||
    t.startsWith('[SCHEDULE REMINDER BATCH]') ||
    t.startsWith('【定时提醒') ||
    t.startsWith('【闹钟提醒') ||
    t.startsWith('[ALARM') ||
    t.startsWith('[TIMER') ||
    t.startsWith('Scheduled task ') ||
    t.startsWith('Timer fired') ||
    t.startsWith('Agent ') ||
    t.startsWith('Background subagent ')
  ) {
    return true
  }
  return EXTRA_HARNESS_PREFIXES.some((p) => t.startsWith(p))
}

function findRealTrailingUserIndex(messages) {
  // 找到最后一条 assistant 之后的区间；若区间内已有 tool 结果则说明是工具中间步，不重复注入
  let lastAssistantIdx = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m && m.role === 'assistant') {
      lastAssistantIdx = i
      break
    }
  }
  for (let i = messages.length - 1; i > lastAssistantIdx; i--) {
    const m = messages[i]
    if (m && m.role === 'tool') return -1
  }
  for (let i = messages.length - 1; i > lastAssistantIdx; i--) {
    const m = messages[i]
    if (!m || m.role !== 'user') continue
    const txt = extractText(m)
    if (!txt || isSyntheticHarnessText(txt)) continue
    return i
  }
  return -1
}

function extractText(message) {
  try {
    const content = message?.content
    if (typeof content === 'string') return content.trim()
    if (Array.isArray(content)) {
      return content
        .map((b) => {
          if (typeof b === 'string') return b
          if (!b || typeof b !== 'object') return ''
          // 跳过 thinking / reasoning / toolCall 等非正文块，避免 [agy] 内部英文摘要混进助手发言
          if (b.type && b.type !== 'text') return ''
          return typeof b.text === 'string' ? b.text : ''
        })
        .filter((s) => s && !/^\s*\[agy\]/i.test(s))
        .join('\n')
        .trim()
    }
    if (typeof message?.text === 'string') return message.text.trim()
  } catch {}
  return ''
}

function sessionIdOf(session) {
  return typeof session?.id === 'string' ? session.id : ''
}

function inScope(session, wantCwd) {
  if (!wantCwd) return true
  const raw = String(session?.header?.cwd ?? '').trim()
  if (!raw) return true
  return normWinPath(raw) === wantCwd
}

export function apply(ctx, config) {
  const cfg = normalize(config)
  if (!cfg.enabled) return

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

  log('info', `apply start db=${cfg.dbPath} scope=${cfg.scopeCwd || '*'} tailInject=${cfg.injectIntoUserTail}`)

  const worker = new MindWorkerClient({
    pythonPath: cfg.pythonPath,
    workerPath: cfg.workerPath,
    dbPath: cfg.dbPath,
    sessionScope: cfg.sessionScope,
    defaultTimeoutMs: cfg.recallTimeoutMs,
    onLog: log,
  })

  // 预热 worker（后台静默启动，不阻塞 apply）
  void worker.ensureStarted().then(
    (info) => log('info', `worker ready db=${info?.db_path} continuity=${info?.continuity_ok}`),
    (err) => log('warn', `worker warmup failed (fail-open): ${err?.message || err}`),
  )

  /** 每个 agent/session 的最近一轮文本与当前挂载的 <心智> 上下文 */
  const turnBuffers = new Map() // sid -> { lastUserText, lastAssistantText, turnSeq, lastContextText }
  const mountedAgents = new Map() // agent -> { offContext, offs }
  /** 按干净用户文本缓存最近算好的 <心智> 文本，供 llm/stream 0ms 同步读取穿透反重力桥 */
  const preparedCache = new Map() // cleanText -> { ctxText, ts }
  const CACHE_TTL_MS = 120_000

  function setPreparedCache(rawText, ctxText, sid = '') {
    const key = stripInjectedTags(rawText)
    if (!key) return
    const cacheKey = sid ? `${sid}\0${key}` : key
    const entry = { ctxText: String(ctxText || '').trim(), ts: Date.now() }
    preparedCache.set(cacheKey, entry)
    while (preparedCache.size > 48) {
      const firstKey = preparedCache.keys().next().value
      if (firstKey !== undefined) preparedCache.delete(firstKey)
    }
  }

  function getPreparedCache(rawText, sid = '') {
    const key = stripInjectedTags(rawText)
    if (!key) return null
    const cacheKey = sid ? `${sid}\0${key}` : key
    const hit = preparedCache.get(cacheKey)
    if (!hit) return null
    if (Date.now() - hit.ts > CACHE_TTL_MS) {
      preparedCache.delete(cacheKey)
      return null
    }
    return hit.ctxText
  }

  function prepareSyncFallback(cleanText, sessionId = '') {
    try {
      const t0 = Date.now()
      const payload = JSON.stringify({
        id: 'sync_once',
        op: 'prepare_context',
        params: {
          user_text: cleanText,
          session_scope: cfg.sessionScope,
          session_id: sessionId || undefined,
          recall_budget: cfg.recallBudget,
          attention_budget: cfg.attentionBudget,
          max_chars: cfg.maxChars,
          include_emotion: cfg.includeEmotion,
        },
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
          if (obj && obj.ok && obj.result) {
            const ctxText = String(obj.result.context_text || '').trim()
            setPreparedCache(cleanText, ctxText, sessionId)
            log('info', `sync fallback ok (${Date.now() - t0}ms, len=${ctxText.length})`)
            return ctxText
          }
        } catch {}
      }
    } catch (err) {
      log('warn', `sync fallback fail-open: ${err?.message || err}`)
    }
    return ''
  }

  const MAX_TURN_BUFFERS = 128

  function bufOf(sid) {
    let b = turnBuffers.get(sid)
    if (!b) {
      b = {
        lastUserText: '',
        lastAssistantText: '',
        turnSeq: 0,
        lastContextText: '',
        lastPreparedFor: '',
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

  function clearAgentContext(agent) {
    const entry = mountedAgents.get(agent)
    if (!entry || !entry.offContext) return
    try {
      entry.offContext()
    } catch {}
    entry.offContext = null
  }

  async function refreshContextFor(agent, userText) {
    const sid = sessionIdOf(agent?.session) || String(agent?.id || 'default')
    if (!inScope(agent?.session, cfg.scopeCwd)) return
    const text = String(userText || '').trim()
    if (!text) return

    const buf = bufOf(sid)
    const key = `${buf.turnSeq}:${text}`
    if (buf.lastPreparedFor === key) return
    buf.lastPreparedFor = key

    let res
    try {
      res = await worker.call(
        'prepare_context',
        {
          user_text: text,
          session_scope: cfg.sessionScope,
          session_id: sid,
          recall_budget: cfg.recallBudget,
          attention_budget: cfg.attentionBudget,
          max_chars: cfg.maxChars,
          include_emotion: cfg.includeEmotion,
        },
        cfg.recallTimeoutMs,
      )
    } catch (err) {
      log('warn', `prepare_context fail-open: ${err?.message || err}`)
      clearAgentContext(agent)
      return
    }

    const ctxText = String(res?.context_text || '').trim()
    buf.lastContextText = ctxText
    setPreparedCache(text, ctxText, sid)
    log('info', `prepare_context ok sid=${sid} len=${ctxText.length} q=${text.slice(0, 24)}`)

    const agentCtx = agent?.ctx
    if (!agentCtx?.systemPrompt || typeof agentCtx.systemPrompt.context !== 'function') return

    clearAgentContext(agent)
    if (!ctxText) return

    try {
      const off = agentCtx.systemPrompt.context({
        name: 'qingyi-mind',
        order: cfg.order,
        interpolate: false,
        required: true,
        text: ctxText,
      })
      const entry = mountedAgents.get(agent)
      if (entry) entry.offContext = off
      else mountedAgents.set(agent, { offContext: off, offs: [] })
    } catch (err) {
      log('warn', `systemPrompt.context mount failed: ${err?.message || err}`)
    }
  }

  // 带外写队列：绝不阻塞 agent/turn-stopping
  const writeQueue = []
  let draining = false
  async function drainWrites() {
    if (draining) return
    draining = true
    try {
      while (writeQueue.length > 0) {
        const job = writeQueue.shift()
        try {
          const r = await worker.call('record_turn', job, cfg.writeTimeoutMs)
          log('info', `record_turn ok turn=${job.turn_id} emotion=${r?.emotion?.rule || 'none'}`)
        } catch (err) {
          log('warn', `record_turn fail-open: ${err?.message || err}`)
        }
      }
    } finally {
      draining = false
    }
  }

  function enqueueTurnRecord(job) {
    writeQueue.push(job)
    setImmediate(() => void drainWrites())
  }

  function mountAgent(agent) {
    if (!agent || mountedAgents.has(agent)) return
    if (!inScope(agent.session, cfg.scopeCwd)) return
    const offs = []
    mountedAgents.set(agent, { offContext: null, offs })

    const sid = sessionIdOf(agent.session) || String(agent.id || 'default')
    const agentCtx = agent.ctx

    if (agentCtx && typeof agentCtx.on === 'function') {
      try {
        offs.push(
          agentCtx.on('agent/inbox/inserted', (payload) => {
            try {
              const msg = payload?.message ?? payload
              const src = String(msg?.source?.kind ?? '')
              if (src && SILENT_TURN_SOURCES.has(src)) {
                const buf = bufOf(sid)
                buf.skipRecordTurn = true
                buf.lastUserText = ''
                buf.lastAssistantText = ''
                return
              }
              if (src && CONTEXT_SOURCES.has(src)) return
              const txt = extractText(msg)
              if (!txt) return
              const buf = bufOf(sid)
              buf.skipRecordTurn = false
              buf.turnSeq += 1
              buf.lastUserText = txt
              buf.lastAssistantText = ''
              void refreshContextFor(agent, txt)
            } catch {}
          }),
        )
      } catch {}

      try {
        offs.push(
          agentCtx.on('agent/turn-stopping', () => {
            try {
              const buf = bufOf(sid)
              if (buf.skipRecordTurn) {
                buf.skipRecordTurn = false
                buf.lastUserText = ''
                buf.lastAssistantText = ''
                return
              }
              const u = buf.lastUserText
              const a = buf.lastAssistantText
              if (!u && !a) return
              const turnId = `${sid}:${buf.turnSeq}:${Date.now()}`
              buf.lastUserText = ''
              buf.lastAssistantText = ''
              enqueueTurnRecord({
                user_text: u,
                assistant_text: a,
                session_scope: cfg.sessionScope,
                session_id: sid,
                turn_id: turnId,
                source: 'dsh_chat',
              })
            } catch {}
          }),
        )
      } catch {}
    }
  }

  function unmountAgent(agent) {
    const entry = mountedAgents.get(agent)
    if (!entry) return
    clearAgentContext(agent)
    for (const off of entry.offs) {
      try {
        if (typeof off === 'function') off()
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
      if (!stillUsed) turnBuffers.delete(sid)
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
      const agent = payload?.agent ?? payload
      mountAgent(agent)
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
    ctx.on('agent/inbox/inserted', (payload) => {
      try {
        const agent = payload?.agent
        if (!agent) return
        if (!mountedAgents.has(agent)) mountAgent(agent)
        const msg = payload?.message ?? payload
        const src = String(msg?.source?.kind ?? '')
        const sid = sessionIdOf(agent.session) || String(agent.id || 'default')
        if (src && SILENT_TURN_SOURCES.has(src)) {
          const buf = bufOf(sid)
          buf.skipRecordTurn = true
          buf.lastUserText = ''
          buf.lastAssistantText = ''
          return
        }
        if (src && CONTEXT_SOURCES.has(src)) return
        const txt = extractText(msg)
        if (!txt) return
        const buf = bufOf(sid)
        buf.skipRecordTurn = false
        if (buf.lastUserText !== txt) {
          buf.turnSeq += 1
          buf.lastUserText = txt
          buf.lastAssistantText = ''
        }
        void refreshContextFor(agent, txt)
      } catch {}
    })
  } catch {}

  try {
    ctx.on('session/event', (session, event) => {
      try {
        if (!inScope(session, cfg.scopeCwd)) return
        const sid = sessionIdOf(session)
        if (!sid) return
        const buf = bufOf(sid)
        if (event?.type === 'user/message') {
          const srcKind = String(event.data?.source?.kind ?? '')
          if (srcKind && SILENT_TURN_SOURCES.has(srcKind)) {
            buf.skipRecordTurn = true
            buf.lastUserText = ''
            buf.lastAssistantText = ''
            return
          }
          if (srcKind && srcKind !== 'user' && srcKind !== 'qq') return
          const txt = extractText(event.data)
          if (txt) {
            buf.skipRecordTurn = false
            buf.turnSeq += 1
            buf.lastUserText = txt
            buf.lastAssistantText = ''
          }
        } else if (event?.type === 'assistant/message') {
          if (buf.skipRecordTurn) return
          const txt = extractText(event.data?.message || event.data)
          if (txt) buf.lastAssistantText = txt
        }
      } catch {}
    })
  } catch {}

  // 2.5) llm/stream 副本尾注通道：穿透 dsh-agy-link (forwardSystemPrompt=false)，严格按 sessionId -> cwd 工作区隔离，绝不串到外区窗口，绝不落盘污染历史
  if (cfg.injectIntoUserTail) {
    const clonedOptions = new WeakSet()

    const isRequestInScope = (options) => {
      if (!cfg.scopeCwd) return true
      const reqSid = typeof options?.sessionId === 'string' ? options.sessionId.trim() : ''

      // 1) 优先按 options.sessionId 精确核对该会话自己的 cwd，绝不因为后台挂着本区窗口就误伤外区会话
      if (reqSid) {
        // 先查已挂载的本区 agent
        for (const a of mountedAgents.keys()) {
          if (sessionIdOf(a?.session) === reqSid) return true
        }
        // 再查 agents 服务里的全部会话（可明确识别外区会话并拒绝）
        try {
          const agentsSvc = typeof ctx?.get === 'function' ? ctx.get('agents') : ctx?.agents
          if (agentsSvc && typeof agentsSvc.list === 'function') {
            for (const a of agentsSvc.list() || []) {
              if (sessionIdOf(a?.session) === reqSid) {
                if (inScope(a?.session, cfg.scopeCwd)) {
                  mountAgent(a)
                  return true
                }
                return false
              }
            }
          }
        } catch {}
        // 再查 sessions 服务
        try {
          const sessionsSvc = typeof ctx?.get === 'function' ? ctx.get('sessions') : ctx?.sessions
          const sess =
            sessionsSvc && typeof sessionsSvc.get === 'function' ? sessionsSvc.get(reqSid) : null
          if (sess) return inScope(sess, cfg.scopeCwd)
        } catch {}
        // 有 sessionId 却不在本区已知会话中时，保守放行不注入，绝不串台
        return false
      }

      // 2) 极少数不带 sessionId 的调用：仅当存在本区 agent 且无外区混淆时兜底
      if (mountedAgents.size > 0) return true
      try {
        const agentsSvc = typeof ctx?.get === 'function' ? ctx.get('agents') : ctx?.agents
        if (agentsSvc && typeof agentsSvc.list === 'function') {
          for (const a of agentsSvc.list() || []) {
            if (inScope(a?.session, cfg.scopeCwd)) {
              mountAgent(a)
              return true
            }
          }
          return false
        }
      } catch {}
      return false
    }

    try {
      ctx.on('llm/stream', function (options, next) {
        if (!options || typeof options !== 'object') return next()
        if (clonedOptions.has(options)) return next()
        if (options.purpose !== undefined) return next()

        const runtime = this && typeof this.stream === 'function' ? this : null
        if (!runtime) return next()
        if (!isRequestInScope(options)) return next()

        const messages = options.messages
        if (!Array.isArray(messages) || messages.length === 0) return next()

        // 精准定位最后一条 assistant 之后的最新一条真人 user 消息（跳过 Time sampled... 等系统壳），工具中间步不重复塞
        const targetIdx = findRealTrailingUserIndex(messages)
        if (targetIdx < 0) return next()
        const targetMsg = messages[targetIdx]

        const rawUserText = extractText(targetMsg)
        if (!rawUserText || rawUserText.includes('<心智>')) return next()

        const cleanText = stripInjectedTags(rawUserText)
        if (!cleanText) return next()

        const reqSid = typeof options?.sessionId === 'string' ? options.sessionId.trim() : ''
        let ctxText = getPreparedCache(cleanText, reqSid)
        if (ctxText === null) {
          ctxText = prepareSyncFallback(cleanText, reqSid)
        }
        if (!ctxText) return next()

        let nextTarget
        if (Array.isArray(targetMsg.content)) {
          nextTarget = { ...targetMsg, content: [...targetMsg.content, { type: 'text', text: ctxText }] }
        } else if (typeof targetMsg.content === 'string') {
          nextTarget = { ...targetMsg, content: `${targetMsg.content}\n\n${ctxText}` }
        } else {
          return next()
        }

        const nextMessages = messages.slice()
        nextMessages[targetIdx] = nextTarget
        const copy = { ...options, messages: nextMessages }
        clonedOptions.add(copy)

        try {
          const stream = runtime.stream(copy)
          log('info', `llm/stream tail-injected idx=${targetIdx}/${messages.length - 1} len=${ctxText.length} q=${cleanText.slice(0, 24)}`)
          return stream
        } catch (err) {
          clonedOptions.delete(copy)
          log('warn', `llm/stream re-enter failed (fail-open): ${err?.message || err}`)
          return next()
        }
      })
    } catch (err) {
      log('warn', `llm/stream hook skipped: ${err?.message || err}`)
    }
  }

  // 3) 注册 4 个干净工具给 Agent 主动调用
  try {
    ctx.inject(['tools'], (scope) => {
      if (!scope?.tools || typeof scope.tools.register !== 'function') return

      const reg = (def) => {
        if (typeof scope.effect === 'function') {
          scope.effect(() => scope.tools.register(def))
        } else {
          scope.tools.register(def)
        }
      }

      reg({
        name: 'mind_remember',
        description:
          '往心智账本里记一条有依据的承诺（commitment）、目标（goal）或信念（belief）。走单一写入者校验，不凭空编造。',
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            kind: {
              type: 'string',
              enum: ['commitment', 'goal', 'belief'],
              description: '要记的类型：commitment（答应他的事/约定）、goal（自己想做的事）、belief（确认过的事实或规矩）。',
            },
            text: { type: 'string', description: '具体内容。' },
            quote: { type: 'string', description: '来源原句片段（记 belief 时可选，默认取 source_text）。' },
            source_text: { type: 'string', description: '原话或背景出处。' },
            due_hours: { type: 'number', description: '仅 commitment 可选：多少小时后到期。' },
          },
          required: ['kind', 'text'],
        },
        output: {
          schema: {
            type: 'object',
            properties: { ok: { type: 'boolean' }, text: { type: 'string' } },
          },
          render: (_args, value) => [{ type: 'text', text: value?.text ?? '记录失败。' }],
        },
        async execute(args) {
          const kind = String(args?.kind || '').trim()
          const text = String(args?.text || '').trim()
          if (!text) return { ok: false, text: '内容不能为空。' }
          try {
            if (kind === 'commitment') {
              const dueTs = Number.isFinite(Number(args?.due_hours)) && Number(args.due_hours) > 0
                ? Date.now() / 1000 + Number(args.due_hours) * 3600
                : null
              const res = await worker.call(
                'add_commitment',
                { text, due_ts: dueTs, source_text: args?.source_text || text, session_scope: cfg.sessionScope },
                cfg.writeTimeoutMs,
              )
              const cid = res?.projection?.object_ids?.commitment || ''
              return { ok: Boolean(res?.ok), text: res?.ok ? `已记下承诺 [${cid}]：${text}` : `未写入：${JSON.stringify(res?.projection?.reasons || [])}` }
            }
            if (kind === 'goal') {
              const res = await worker.call(
                'add_goal',
                { text, source_text: args?.source_text || text, session_scope: cfg.sessionScope },
                cfg.writeTimeoutMs,
              )
              return { ok: Boolean(res?.ok), text: res?.ok ? `已记下目标 [${res.goal_id}]：${text}` : '写入目标失败。' }
            }
            const res = await worker.call(
              'commit_belief',
              {
                proposition: text,
                quote: args?.quote || '',
                source_text: args?.source_text || text,
                session_scope: cfg.sessionScope,
              },
              cfg.writeTimeoutMs,
            )
            const bid = res?.projection?.object_ids?.belief || ''
            return {
              ok: Boolean(res?.ok),
              text: res?.ok
                ? `已落账信念 [${bid}]（来源事件 ${res.event_id}）：${text}`
                : `准入/来源门未通过（${res?.projection?.decision}）：${(res?.projection?.reasons || []).join(', ')}`,
            }
          } catch (err) {
            return { ok: false, text: `心智引擎暂不可用（不影响聊天）：${err?.message || err}` }
          }
        },
      })

      reg({
        name: 'mind_complete',
        description: '把一条已记下的承诺（cmt_...）或目标（gol_.../g_...）标记为已完成（kept）或取消（cancelled），之后不再主动提醒。',
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            id: { type: 'string', description: '承诺或目标 ID（例如 cmt_xxx 或 gol_xxx）。' },
            status: { type: 'string', enum: ['kept', 'cancelled', 'broken'], description: '默认 kept。' },
            note: { type: 'string', description: '简短完成说明（可选）。' },
          },
          required: ['id'],
        },
        output: {
          schema: {
            type: 'object',
            properties: { ok: { type: 'boolean' }, text: { type: 'string' } },
          },
          render: (_args, value) => [{ type: 'text', text: value?.text ?? '操作失败。' }],
        },
        async execute(args) {
          try {
            const res = await worker.call(
              'complete_commitment',
              {
                id: String(args?.id || '').trim(),
                status: String(args?.status || 'kept'),
                note: String(args?.note || ''),
                session_scope: cfg.sessionScope,
              },
              cfg.writeTimeoutMs,
            )
            return {
              ok: Boolean(res?.ok),
              text: res?.ok
                ? `已更新 [${res.id}] 为 ${res.status}：${res.text}`
                : res?.error && res.error !== 'not_found'
                  ? `更新失败 [${args?.id}]：${res.error}`
                  : `未找到对象：${args?.id}`,
            }
          } catch (err) {
            return { ok: false, text: `心智引擎暂不可用：${err?.message || err}` }
          }
        },
      })

      reg({
        name: 'mind_explain',
        description: '查询某条信念或关键词的因果证据链（当前结论、历史修订原因、逐字原句出处与原始事件时间）。',
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            query: { type: 'string', description: '信念 ID（bel_...）或关键词。' },
            limit: { type: 'integer', description: '最多返回几条链，默认 3。' },
          },
          required: ['query'],
        },
        output: {
          schema: {
            type: 'object',
            properties: { ok: { type: 'boolean' }, text: { type: 'string' } },
          },
          render: (_args, value) => [{ type: 'text', text: value?.text ?? '查不到。' }],
        },
        async execute(args) {
          try {
            const res = await worker.call(
              'explain_belief',
              { query: String(args?.query || '').trim(), limit: num(args?.limit, 3, 1, 8) },
              cfg.writeTimeoutMs,
            )
            const chains = res?.chains || []
            if (!chains.length) return { ok: true, text: `没查到与「${args?.query}」相关的信念证据链。` }
            const lines = chains.map((c) => {
              const spanStr = (c.spans || []).map((s) => `原句[${s.event_id}]:「${s.quote.slice(0, 80)}」`).join('；')
              const revStr = (c.revisions || []).length
                ? `修订 ${c.revisions.length} 次（最近理由：${c.revisions[0].reason || '无'}）`
                : '未修订'
              return `- [${c.belief_id}] (${c.status}, ${c.source}, ${c.last_ts}) ${c.proposition}\n  证据: ${spanStr || '无逐字 span'} | ${revStr}`
            })
            return { ok: true, text: lines.join('\n') }
          } catch (err) {
            return { ok: false, text: `查询失败：${err?.message || err}` }
          }
        },
      })

      reg({
        name: 'mind_recall',
        description: '主动用 Ripple 涟漪检索翻记忆，同时列出当前未完成的承诺与目标。',
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: {
            query: { type: 'string', description: '要找的关键词或问题。' },
            budget: { type: 'integer', description: '最多返回几条记忆线索，默认 5。' },
          },
          required: ['query'],
        },
        output: {
          schema: {
            type: 'object',
            properties: { ok: { type: 'boolean' }, text: { type: 'string' } },
          },
          render: (_args, value) => [{ type: 'text', text: value?.text ?? '查不到。' }],
        },
        async execute(args) {
          try {
            const res = await worker.call(
              'prepare_context',
              {
                user_text: String(args?.query || '').trim(),
                session_scope: cfg.sessionScope,
                recall_budget: num(args?.budget, 5, 1, 10),
                attention_budget: 6,
                max_chars: 2400,
                include_emotion: cfg.includeEmotion,
                apply_session_cooldown: false,
              },
              cfg.writeTimeoutMs,
            )
            return { ok: true, text: res?.context_text || '当前没有命中的记忆线索或未完成承诺。' }
          } catch (err) {
            return { ok: false, text: `检索暂不可用：${err?.message || err}` }
          }
        },
      })
    })
  } catch (err) {
    log('warn', `tools.register skipped: ${err?.message || err}`)
  }

  // 4) 卸载清理
  try {
    ctx.on('dispose', () => {
      for (const agent of [...mountedAgents.keys()]) unmountAgent(agent)
      void worker.stop()
    })
  } catch {}

  // 返回测试句柄（不影响 Cordis，方便 E2E 脚本直接测内部 worker 与延迟）
  return { worker, refreshContextFor, flushWrites: drainWrites }
}
