/**
 * dsh-qingyi-mind 配置归一化、输入清洗、指代追问锚点与上下文判定辅助模块。
 */
import { statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { imageForRecall } from './vision_bridge.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const CONTEXT_SOURCES = new Set(['system', 'plugin', 'compaction', 'context', 'tool', 'idle-wake-fact'])
export const SILENT_TURN_SOURCES = new Set(['idle-wake-fact'])

export const DEFAULTS = {
  enabled: true,
  pythonPath: 'python',
  workerPath: path.resolve(__dirname, 'engine', 'worker.py'),
  viewerPath: path.resolve(__dirname, 'viewer', 'readonly_viewer.py'),
  viewerEnabled: false,
  viewerPort: 8765,
  viewerMode: 'live',
  dbPath: '',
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

export function normWinPath(p) {
  const s = String(p || '').trim()
  if (!s) return ''
  return path.resolve(s).replace(/[\\/]+$/, '').toLowerCase()
}

export function num(v, fallback, min, max) {
  const n = Number(v)
  if (!Number.isFinite(n)) return fallback
  return Math.min(max, Math.max(min, n))
}

export function validDbPath(raw) {
  if (!path.isAbsolute(raw) || /[\0\\/]$/.test(raw) || /[<>|?*":]/.test(raw.slice(path.parse(raw).root.length))) return ''
  try {
    const db = path.resolve(raw)
    const stat = statSync(db, { throwIfNoEntry: false })
    if (stat) return stat.isFile() ? db : ''
    let dir = path.dirname(db)
    while (!statSync(dir, { throwIfNoEntry: false }) && path.dirname(dir) !== dir) dir = path.dirname(dir)
    return statSync(dir).isDirectory() ? db : ''
  } catch { return '' }
}

export function normalize(config) {
  const c = config && typeof config === 'object' ? config : {}
  const str = (v, d) => (typeof v === 'string' && v.trim() ? v.trim() : d)
  const rawScopeCwd = typeof c.scopeCwd === 'string' ? c.scopeCwd.trim() : DEFAULTS.scopeCwd
  const envViewer = String(process.env.QINGYI_VIEWER_ENABLED || '').trim().toLowerCase()
  const viewerEnabled = c.viewerEnabled === true || (c.viewerEnabled == null && ['1', 'true', 'yes', 'on'].includes(envViewer))
  return {
    enabled: c.enabled !== false,
    pythonPath: str(c.pythonPath, DEFAULTS.pythonPath),
    workerPath: path.resolve(str(c.workerPath, DEFAULTS.workerPath)),
    viewerPath: path.resolve(str(c.viewerPath, DEFAULTS.viewerPath)),
    viewerEnabled,
    viewerPort: Math.floor(num(c.viewerPort ?? process.env.QINGYI_VIEWER_PORT, DEFAULTS.viewerPort, 1024, 65535)),
    viewerMode: str(c.viewerMode, DEFAULTS.viewerMode) === 'demo' ? 'demo' : 'live',
    dbPath: validDbPath(str(c.dbPath, '')),
    allowedSessions: c.allowedSessionIds == null ? null :
      new Set(Array.isArray(c.allowedSessionIds) ? c.allowedSessionIds : []),
    scopeCwd: path.isAbsolute(rawScopeCwd) ? normWinPath(rawScopeCwd) : '',
    sessionScope: str(c.sessionScope, DEFAULTS.sessionScope),
    recallBudget: num(c.recallBudget, DEFAULTS.recallBudget, 0, 10),
    sameSessionExcludeRecentTurns: c.sameSessionExcludeRecentTurns ?? c.same_session_exclude_recent_turns,
    attentionBudget: num(c.attentionBudget, DEFAULTS.attentionBudget, 0, 10),
    handoffTurns: num(c.handoffTurns, 10, 0, 100),
    handoffChars: num(c.handoffChars, 1400, 0, 12000),
    maxChars: num(c.maxChars, DEFAULTS.maxChars, 200, 6000),
    includeEmotion: c.includeEmotion !== false,
    injectIntoUserTail: c.injectIntoUserTail !== false,
    postToolRecall: c.postToolRecall !== false,
    postToolMaxPerTurn: Math.floor(num(c.postToolMaxPerTurn, 1, 0, 2)),
    visionRecallEnabled: c.visionRecallEnabled !== false,
    reuseAsyncContext: c.reuseAsyncContext !== false,
    allowSyncFallback: c.allowSyncFallback !== false,
    logFile: typeof c.logFile === 'string' ? c.logFile.trim() : DEFAULTS.logFile,
    recallTimeoutMs: num(c.recallTimeoutMs, DEFAULTS.recallTimeoutMs, 100, 5000),
    syncFallbackTimeoutMs: num(c.syncFallbackTimeoutMs, DEFAULTS.syncFallbackTimeoutMs, 200, 5000),
    writeTimeoutMs: num(c.writeTimeoutMs, DEFAULTS.writeTimeoutMs, 300, 10000),
    order: num(c.order, DEFAULTS.order, 0, 9999),
  }
}

export function stripInjectedTags(text) {
  return String(text || '')
    .replace(/<tail-note>[\s\S]*?<\/tail-note>/gi, ' ')
    .replace(/<心智>[\s\S]*?<\/心智>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

const GENERIC = new Set('cli api http https www com cn qq dsh ai llm gpu cpu url json html app sdk mcp the and for you can how why is it in to of do that this model models bug bugs'.split(' '))
export const SUMMARY = /^(?:\[conversation so far\]|[\[【]?(?:上下文压缩摘要|压缩摘要|对话摘要|历史摘要|conversation summary|context summary|compaction summary)(?:[\]】:\s：]|$)|<(?:summary|compaction)>|This session is being continued from a previous conversation)/i

export function cleanInput(text) {
  return stripInjectedTags(text).replace(/【\s*\/?QQ[^】]*】|[（(]\s*(?:这台机器|原文里的【】已换成)[^）)]*[）)]?|[<\[]\/?QQ[>\]]/gi, '').trim()
}

export function anchorsOf(text) {
  const names = [...text.matchAll(/[a-zA-Z][a-zA-Z0-9_-]{1,39}|[「《“\x60]([^」》”\x60]{2,18})[」》”\x60]|(?:反重力|清漪|深度求索|通义千问|豆包|文心一言|小米|华为|苹果)/g)]
    .map(m => (m[1] || m[0]).toLowerCase())
    .filter(t => !GENERIC.has(t) && !/^(?:模型|项目|插件|工具|服务|接口|系统|软件|那个|那俩)$/.test(t))
  return [...new Set(names)].sort((a, b) => Number(/^[a-z]/.test(b)) - Number(/^[a-z]/.test(a))).slice(0, 2)
}

export const TOPIC_CHANGE = /换个话题|说回|另外|转到|换成|改用|再说说|别的|关于|[\u4e00-\u9fff]{2,8}(?:项目|插件|服务|公司|手机|汽车|银行)/

export function followupHints(buf, text) {
  const prev = buf?.previous
  if (!prev || !buf.turnId || prev.turnId === buf.turnId) return []
  const age = Date.now() / 1000 - prev.at
  const q = cleanInput(text)
  // “咱这套”可回看三轮。“它”等弱指代仍限上一轮短追问。
  const specific = /[这那]套|(?:咱们?|我们)的?[这那]个/.test(q)
  if (age < 0 || age > 180 || buf.turnSeq - prev.seq > (specific ? 3 : 1) ||
      [...q].length > (specific ? 128 : 36) || q !== cleanInput(buf.lastUserText) ||
      (!specific && !/(?:那俩|那两个|那个|它|这两个|这俩|这个|刚才那个|怎么又|上一个|前者|后者)/.test(q)) ||
      TOPIC_CHANGE.test(q) || anchorsOf(q).length) return []
  return prev.anchors
}

export function noteCompression(buf) {
  if (!buf.compressed) {
    buf.compressed = true
    buf.request = null
  }
}

const EXTRA_HARNESS_PREFIXES = String(process.env.QINGYI_EXTRA_NOISE_PREFIXES || '')
  .split(/[\r\n,;]+/)
  .map((s) => s.trim())
  .filter(Boolean)

// 只匹配客户端或配置项，保留 “The user changed their mind.” 等普通英文。
const SETTINGS_CHANGE = /^The user (?:changed|updated) (?:(?:the|their|your) )?(?:app|application|client|model|theme|language|permissions?|(?:[\w-]+ )?(?:settings?|preferences?|configuration))\b/

/** 跳过宿主框架塞在末尾的系统遥测/提醒/调度/子代理回报壳，定位真正的真人 user 消息 */
export function isSyntheticHarnessText(text) {
  const t = String(text || '').trimStart()
  if (
    t.startsWith('Time sampled while preparing') ||
    SETTINGS_CHANGE.test(t) ||
    t.startsWith('<USER_SETTINGS_CHANGE>') ||
    t.startsWith('<system-reminder>') ||
    t.startsWith('Current runtime context') ||
    t.startsWith('[model changed:') ||
    SUMMARY.test(t) ||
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

export function extractText(message) {
  try {
    const content = message?.content
    if (typeof content === 'string') return content.trim()
    if (Array.isArray(content)) {
      return content
        .map((b) => {
          if (typeof b === 'string') return b
          if (!b || typeof b !== 'object') return ''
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

export function findRealTrailingUserIndex(messages) {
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

export function trailingImageIndex(messages, textIndex) {
  let imageIndex = -1
  for (let i = messages.length - 1; i > textIndex; i--) {
    const m = messages[i]
    if (m?.role === 'assistant') break
    if (m?.role === 'tool') return -1
    if (imageIndex < 0 && m?.role === 'user' && !extractText(m) && imageForRecall(m, '')) imageIndex = i
  }
  return imageIndex < 0 ? textIndex : imageIndex
}

const READ_TOOLS = new Set(['bili_subtitle', 'web_fetch'])

export function toolRecallBody(text) {
  if (text.length <= 3000 || !text.startsWith('{')) return text.slice(0, 3000)
  try {
    const data = JSON.parse(text)
    if (data.error || data.isError || data.ok === false || data.success === false ||
        [data.status, data.code].some(v => /^[45]\d\d$|^error$/i.test(v))) return ''
    const title = typeof data.title === 'string' ? data.title.slice(0, 200) : ''
    let body = [data.text, data.content, data.description, data.summary]
      .find(s => typeof s === 'string' && s.trim())?.slice(0, 3000) || ''
    let sample = JSON.stringify({ title, text: body })
    while (sample.length > 3000) {
      body = body.slice(0, Math.floor(body.length * 2900 / sample.length))
      sample = JSON.stringify({ title, text: body })
    }
    return sample
  } catch {
    return ''
  }
}

export function isReadTool(name) {
  if (typeof name !== 'string') return false
  if (READ_TOOLS.has(name)) return true
  const parts = name.split('__')
  return parts[0] === 'mcp' && parts.length >= 3 && READ_TOOLS.has(parts.at(-1)) &&
    parts.slice(1, -1).every(part => /^[\w.-]+$/.test(part) && !part.startsWith('mind_'))
}

export function readToolIndex(messages) {
  const index = messages.findLastIndex(m => m?.role === 'assistant')
  const assistant = messages[index]
  if (!assistant || hasChildContext(assistant)) return -1
  for (let i = messages.length - 1; i > index; i--) {
    const m = messages[i]
    if (m?.role === 'user' && !isSyntheticHarnessText(extractText(m))) return -1
    if (m?.role !== 'tool') continue
    const id = m.tool_call_id || m.toolCallId
    let name = m.name || m.toolName
    if (!name && id) {
      const calls = [assistant.tool_calls, assistant.toolCalls, assistant.toolCall,
        ...(Array.isArray(assistant.content) ? assistant.content.filter(c => c?.type === 'toolCall') : [])].flat()
      const call = calls.find(c => (c?.id || c?.tool_call_id || c?.toolCallId) === id)
      name = call?.function?.name || call?.name || call?.toolName
    }
    if (isReadTool(name)) return i
  }
  return -1
}

export function postToolState() {
  return { count: 0, busy: false, calls: new Set(), hashes: new Set(), ids: new Set() }
}

export function sessionIdOf(session) {
  return typeof session?.id === 'string' ? session.id.trim() : ''
}

export function isChild(value) {
  if (!value) return false
  return Boolean(value.subagent || value.subAgent || value.isSubagent || value.isSubAgent ||
    value.parentSessionId || value.parentSession || value.parentAgent || value.parentAgentId || value.parentId ||
    value.delegationDepth > 0 ||
    [value.origin, value.kind, value.role, value.type, value.agentRole].some(
      v => typeof v === 'string' && /^(?:sub[-_ ]?agent|child(?:[-_ ]?agent)?)(?:$|[:/_-])/i.test(v.trim())))
}

// Cordis Context.is 使用这个全局标记。读取代理上的未知属性会触发服务解析，
// 即使使用 ?. 也会抛出 without inject。普通 ctx 元数据仍须参与子代理隔离。
export const CORDIS_CONTEXT = Symbol.for('cordis.is')

export function metadata(value) {
  return value?.[CORDIS_CONTEXT] ? undefined : value
}

export function hasChildContext(input) {
  const value = metadata(input)
  if (!value) return false
  const agent = metadata(value.agent)
  return [value, value.ctx, value.context, value.session, agent, agent?.ctx, value.source].some(candidate => {
    const item = metadata(candidate)
    if (!item) return false
    const session = metadata(item.session)
    return isChild(item) || isChild(metadata(item.header)) || isChild(session) ||
      isChild(metadata(session?.header)) || isChild(metadata(item.agent))
  })
}

export function matchesWorkspace(session, wantCwd, agent) {
  const raw = session?.header?.cwd ?? session?.cwd
  return Boolean(wantCwd && sessionIdOf(session) && typeof raw === 'string' &&
    path.isAbsolute(raw.trim()) && normWinPath(raw) === wantCwd &&
    !hasChildContext(session) && !hasChildContext(agent))
}
