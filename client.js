/**
 * Qingyi-Mind Node.js <-> Python 常驻 stdio NDJSON 客户端。
 *
 * 工程底线：
 *   1. 拉起一次 Python worker 后常驻复用，热请求 2~15ms；
 *   2. 任何超时、进程崩溃、JSON 畸形都立刻 reject 并在退避后按需重启，
 *      调用方可安全 fail-open，绝不阻塞或拖垮正常聊天；
 *   3. 插件 dispose 时彻底关闭子进程，不留僵尸进程。
 */
import { spawn } from 'node:child_process'
import path from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const DEFAULT_WORKER_PATH = path.resolve(__dirname, 'engine', 'worker.py')
export class MindWorkerClient {
  constructor(opts = {}) {
    this.pythonPath = opts.pythonPath || 'python'
    this.workerPath = opts.workerPath || DEFAULT_WORKER_PATH
    if (!opts.dbPath || !path.isAbsolute(opts.dbPath)) throw new Error('missing_absolute_db_path')
    this.dbPath = opts.dbPath
    this.sessionScope = opts.sessionScope || 'private:default'
    this.startupTimeoutMs = Number(opts.startupTimeoutMs) || 4000
    this.defaultTimeoutMs = Number(opts.defaultTimeoutMs) || 2500
    this.restartBackoffMs = Number(opts.restartBackoffMs) || 1500
    this.onLog = typeof opts.onLog === 'function' ? opts.onLog : () => {}

    this.proc = null
    this.rl = null
    this.readyPromise = null
    this.pending = new Map()
    this.seq = 0
    this.disposed = false
    this.stopPromise = null
    this.lastCrashAt = 0
  }

  isRunning() {
    return Boolean(this.proc && !this.proc.killed && this.proc.exitCode === null)
  }

  async ensureStarted() {
    if (this.disposed) throw new Error('worker_disposed')
    if (this.readyPromise && this.isRunning()) return this.readyPromise

    if (this.proc) this._teardown(this.proc, new Error('worker_closed'), true)
    const now = Date.now()
    if (this.lastCrashAt && now - this.lastCrashAt < this.restartBackoffMs) {
      throw new Error('worker_restart_backoff')
    }

    this.readyPromise = new Promise((resolve, reject) => {
      let settled = false
      let proc
      try {
        proc = spawn(
          this.pythonPath,
          ['-u', this.workerPath, '--db', this.dbPath, '--scope', this.sessionScope],
          {
            stdio: ['pipe', 'pipe', 'pipe'],
            windowsHide: true,
            env: {
              ...process.env,
              PYTHONUTF8: '1',
              PYTHONIOENCODING: 'utf-8',
            },
          },
        )
      } catch (err) {
        this.lastCrashAt = Date.now()
        this.readyPromise = null
        reject(err)
        return
      }

      this.proc = proc
      const startupTimer = setTimeout(() => {
        if (!settled) {
          settled = true
          if (this.disposed) {
            reject(new Error('worker_stopped'))
            return
          }
          this.onLog('warn', 'worker startup timeout')
          this._teardown(proc, new Error('worker_startup_timeout'), true)
          reject(new Error('worker_startup_timeout'))
        }
      }, this.startupTimeoutMs)

      proc.stderr.setEncoding('utf8')
      proc.stderr.on('data', (chunk) => {
        const msg = String(chunk || '').trim()
        if (msg) this.onLog('warn', 'worker stderr: ' + msg.slice(0, 300))
      })

      const onError = (err) => {
        // During shutdown the exit listener and grace timer own cleanup.
        if (this.disposed) return
        clearTimeout(startupTimer)
        this.onLog('warn', 'worker error: ' + (err?.message || String(err)))
        this._teardown(proc, err, true)
        if (!settled) {
          settled = true
          reject(err)
        }
      }
      proc.on('error', onError)
      proc.stdin.on('error', onError)

      proc.on('exit', (code, signal) => {
        clearTimeout(startupTimer)
        const err = new Error(`worker_exited(code=${code},signal=${signal})`)
        if (proc === this.proc && !this.disposed) {
          this.onLog('warn', err.message)
        }
        this._teardown(proc, err, !this.disposed, false)
        if (!settled) {
          settled = true
          reject(err)
        }
      })

      const rl = createInterface({ input: proc.stdout, crlfDelay: Infinity })
      this.rl = rl
      rl.on('line', (line) => {
        if (proc !== this.proc) return
        const trimmed = String(line || '').trim()
        if (!trimmed) return
        let msg
        try {
          msg = JSON.parse(trimmed)
        } catch {
          this.onLog('warn', 'worker non-json stdout: ' + trimmed.slice(0, 120))
          return
        }
        if (msg.ready === true && !settled) {
          settled = true
          clearTimeout(startupTimer)
          resolve(msg)
          return
        }
        const id = msg.id
        if (id && this.pending.has(id)) {
          const item = this.pending.get(id)
          this.pending.delete(id)
          clearTimeout(item.timer)
          if (msg.ok) item.resolve(msg.result)
          else item.reject(new Error(msg.error || 'worker_rpc_error'))
        }
      })
    })

    return this.readyPromise
  }

  async call(op, params = {}, timeoutMs = this.defaultTimeoutMs) {
    const ready = this.ensureStarted()
    const proc = this.proc
    await ready
    if (this.disposed || proc !== this.proc) throw new Error('worker_closed')
    if (!this.isRunning() || !this.proc?.stdin?.writable) {
      throw new Error('worker_not_writable')
    }
    const id = `r_${++this.seq}_${Date.now()}`
    const payload = JSON.stringify({ id, op, params }) + '\n'
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id)
          reject(new Error(`worker_timeout(${op},${timeoutMs}ms)`))
        }
      }, timeoutMs)

      this.pending.set(id, { resolve, reject, timer })
      try {
        proc.stdin.write(payload, 'utf8')
      } catch (err) {
        clearTimeout(timer)
        this.pending.delete(id)
        reject(err)
      }
    })
  }

  _teardown(proc, reason, markCrash, terminate = true) {
    if (proc !== this.proc) return
    if (markCrash) this.lastCrashAt = Date.now()
    const err = reason instanceof Error ? reason : new Error(String(reason || 'worker_closed'))
    for (const [, item] of this.pending) {
      clearTimeout(item.timer)
      item.reject(err)
    }
    this.pending.clear()
    try {
      this.rl?.close()
    } catch {}
    this.rl = null
    this.proc = null
    this.readyPromise = null
    if (terminate && !proc.killed && proc.exitCode === null && proc.signalCode == null) {
      try {
        proc.kill()
      } catch {}
    }
  }

  stop(timeoutMs = 1500) {
    if (this.stopPromise) return this.stopPromise
    this.disposed = true
    const proc = this.proc
    if (!proc) return Promise.resolve()
    this.stopPromise = new Promise(resolve => {
      const onExit = () => finish(false)
      const finish = (timedOut) => {
        clearTimeout(timer)
        proc.off('exit', onExit)
        proc.off('close', onExit)
        this._teardown(proc, new Error('worker_stopped'), false, timedOut)
        resolve()
      }
      const timer = setTimeout(finish, timeoutMs, true)
      proc.once('exit', onExit)
      proc.once('close', onExit)
      try {
        if (proc.stdin.writable) {
          proc.stdin.end(JSON.stringify({ id: 'bye', op: 'shutdown', params: {} }) + '\n')
        }
      } catch {
        // Give a worker already shutting down until the deadline to exit.
      }
    })
    return this.stopPromise
  }
}
