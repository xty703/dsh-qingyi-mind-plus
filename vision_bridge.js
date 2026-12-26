/**
 * 可选图片摘要召回桥接（仅在用户单发图片且几乎无配文时触发）。
 *
 * 注意：此模块会额外调用一次外部多模态模型把图片转成 15~35 字摘要，再回本地库检索记忆。
 * - 默认接口：https://api.deepseek.com/chat/completions（模型 deepseek-flash）
 * - 可通过配置项自定义：visionApiKey / visionBaseUrl / visionModel / visionTimeoutMs
 * - 未配置可用密钥时自动静默跳过（fail-open），不影响正常聊天与文本记忆召回。
 */
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, realpath, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
let cachedWinEnvKey
let winEnvChecked = false

const IMAGE_PATH = /(?<![\w/\\])(?:[a-z]:[\\/]|\/(?!\/)|\.{1,2}[\\/])[^"\r\n<>|?*（）【】]{1,1024}?\.(?:jpe?g|png|webp|gif)(?![\w./\\])/gi
const PLACEHOLDER = /[（(]\s*(?:对方|宝宝|用户)?\s*发(?:来)?了?\s*(?:\d+\s*张)?\s*图(?:片)?[^）)\n]*[）)]/g
const MAX_BYTES = 12 * 1024 * 1024

function blockImage(block) {
  if (!['image', 'image_url', 'base64', 'input_image'].includes(block?.type)) return
  const src = block.source || block.image || block.image_url || block
  const value = typeof src === 'string' ? src : src.url || src.path || src.filePath || src.base64 || src.data
  if (typeof value !== 'string' || !value.trim()) return
  const mime = src.media_type || src.mimeType || block.mimeType || block.media_type || 'image/jpeg'
  if (!/^(?:data:|https?:|file:)/i.test(value) && !/\.(?:jpe?g|png|webp|gif)$/i.test(value)
      && /^[a-z0-9+/=\s]+$/i.test(value)) return `data:${mime};base64,${value}`
  return value
}

export function imageForRecall(message, text) {
  const blocks = Array.isArray(message.content) ? message.content : []
  let image
  for (const block of blocks) {
    image = blockImage(block)
    if (image) break
  }
  if (!image && !/\.(?:png|jpe?g|gif|webp)\b/i.test(text)) return null
  const caption = text.replace(IMAGE_PATH, match => {
    image ||= match
    return ''
  }).replace(PLACEHOLDER, '').replace(/(?:本地)?(?:图片|图像|文件)(?:本地)?(?:路径|地址)?\s*[:：]/g, '')
    .replace(/[\s\p{P}]/gu, '')
  return image && caption.length <= 12 && [...caption].length <= 6 ? image : null
}

async function resolveWinUserEnv(signal) {
  if (process.platform !== 'win32') return null
  if (!/^[a-z]:\\Users\\[^\\]+$/i.test(homedir())) return null
  if (winEnvChecked) return cachedWinEnvKey
  try {
    const { stdout } = await execFileAsync('reg', ['query', 'HKCU\\Environment', '/v', 'DEEPSEEK_API_KEY'], {
      windowsHide: true, timeout: 1000, signal,
    })
    const m = stdout.match(/DEEPSEEK_API_KEY\s+REG_(?:EXPAND_)?SZ\s+(.+)/i)
    cachedWinEnvKey = m ? m[1].trim() : null
    winEnvChecked = true
    return cachedWinEnvKey
  } catch {
    return null
  }
}

// 只接受 deepseek 节点下的字段。离开该缩进后不能借用其它服务的凭据。
async function resolveKey(config, signal) {
  const direct = config?.visionApiKey?.trim() || process.env.DEEPSEEK_API_KEY?.trim()
  if (direct) return direct
  const winKey = await resolveWinUserEnv(signal)
  if (winKey) return winKey
  const file = path.join(homedir(), '.dsh', '.credentials.yaml')
  const yaml = await readFile(file, { encoding: 'utf8', signal })
  let indent = -1
  for (const line of yaml.split(/\r?\n/)) {
    if (/^\s*(?:#|$)/.test(line)) continue
    const depth = line.search(/\S/)
    if (depth <= indent) indent = -1
    if (/^\s*['"]?deepseek['"]?\s*:\s*(?:#.*)?$/i.test(line)) indent = depth
    else if (indent >= 0) {
      const m = line.match(/^\s*['"]?api_?key['"]?\s*:\s*['"]?([^\s'"#]+)['"]?\s*(?:#.*)?$/i)
      if (m) return m[1]
    }
  }
  return null
}

async function imageUrl(value, cwd, signal) {
  if (/^https?:\/\//i.test(value)) return value
  if (/^data:image\/(?:jpe?g|png|webp|gif);base64,/i.test(value)) {
    return value.length <= MAX_BYTES * 4 / 3 + 64 ? value : null
  }
  if (/^file:\/\//i.test(value)) {
    const url = new URL(value)
    if (url.host) return null
    value = decodeURIComponent(url.pathname).replace(/^\/([a-z]:)/i, '$1')
  }
  // 文本里的路径来自外部。拒绝网络盘、设备路径、非图片及伪装扩展名。
  if (/^[\\/]{2}|:.*:/.test(value) || !/\.(?:png|jpe?g|gif|webp)$/i.test(value)) return null
  const file = await realpath(path.resolve(cwd, value))
  if (/^[\\/]{2}/.test(file) || !/\.(?:png|jpe?g|gif|webp)$/i.test(file)) return null
  const info = await stat(file)
  if (!info.isFile() || info.size > MAX_BYTES || signal.aborted) return null
  const bytes = await readFile(file, { signal })
  const head = bytes.subarray(0, 12).toString('latin1')
  const format = head.startsWith('\xff\xd8\xff') ? 'jpeg'
    : head.startsWith('\x89PNG\r\n\x1a\n') ? 'png'
    : /^GIF8[79]a/.test(head) ? 'gif'
    : /^RIFF....WEBP/s.test(head) ? 'webp' : null
  return format ? `data:image/${format};base64,${bytes.toString('base64')}` : null
}

export function createVisionBridge(config, cwd) {
  const cache = new Map()
  async function request(image, signal) {
    const key = await resolveKey(config, signal)
    if (!key || signal.aborted) return null
    const url = await imageUrl(image, cwd, signal)
    if (!url || signal.aborted) return null
    const hash = createHash('sha256').update(url).digest('hex')
    const hit = cache.get(hash)
    if (hit) {
      cache.delete(hash)
      cache.set(hash, hit)
      return hit
    }
    const task = (async () => {
      const response = await fetch(config?.visionBaseUrl || 'https://api.deepseek.com/chat/completions', {
        method: 'POST', signal, redirect: 'error',
        headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: config?.visionModel || 'deepseek-flash',
          thinking: { type: 'disabled' },
          max_tokens: 80,
          messages: [{ role: 'user', content: [
            { type: 'text', text: '用一句15到35字的简体中文概括图片里的核心物体、场景及主要可读文字，只输出摘要本身，不要前缀和标点解释' },
            { type: 'image_url', image_url: { url, detail: 'auto' } },
          ] }],
        }),
      })
      if (!response.ok || signal.aborted) return null
      const summary = (await response.json())?.choices?.[0]?.message?.content
      if (typeof summary !== 'string' || /[<>]/.test(summary) || signal.aborted) return null
      return [...summary.replace(/\s+/g, ' ').trim()].slice(0, 35).join('') || null
    })()
    cache.set(hash, task)
    if (cache.size > 32) cache.delete(cache.keys().next().value)
    const discard = () => { if (cache.get(hash) === task) cache.delete(hash) }
    signal.addEventListener('abort', discard, { once: true })
    try {
      const summary = await task
      if (!summary) discard()
      return summary
    } catch { discard(); return null }
    finally { signal.removeEventListener('abort', discard) }
  }

  return async (image, parent) => {
    if (parent?.aborted) return null
    const controller = new AbortController()
    let timer, cancel
    const timeout = new Promise(resolve => {
      cancel = () => { controller.abort(); resolve(null) }
      timer = setTimeout(cancel, Number(config?.visionTimeoutMs) || 2500)
      parent?.addEventListener?.('abort', cancel, { once: true })
    })
    try { return await Promise.race([request(image, controller.signal), timeout]) }
    catch { return null }
    finally {
      clearTimeout(timer)
      parent?.removeEventListener?.('abort', cancel)
    }
  }
}
