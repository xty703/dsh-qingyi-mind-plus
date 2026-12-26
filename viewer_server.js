/**
 * Qingyi-Mind 只读可视化面板（v4 React Bento）子进程启动器。
 *
 * 仅监听 127.0.0.1 回环地址，SQLite 以只读 URI（?mode=ro）打开。
 * 任何启动失败均 fail-open，绝不影响主心智插件运行。
 */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
export const DEFAULT_VIEWER_PATH = path.resolve(__dirname, 'viewer', 'readonly_viewer.py')

export function createViewerLauncher(opts = {}) {
  const pythonPath = opts.pythonPath || 'python'
  const viewerPath = opts.viewerPath || DEFAULT_VIEWER_PATH
  const dbPath = opts.dbPath || ''
  const sessionScope = opts.sessionScope || 'private:default'
  const port = Number(opts.port) || 8765
  const mode = opts.mode === 'demo' ? 'demo' : 'live'
  const onLog = typeof opts.onLog === 'function' ? opts.onLog : () => {}

  let proc = null
  let disposed = false

  function start() {
    if (disposed || proc) return
    if (!existsSync(viewerPath)) {
      onLog('warn', `viewer script not found: ${viewerPath}`)
      return
    }
    const args = ['-u', viewerPath, '--port', String(port), '--scope', sessionScope, '--mode', mode]
    if (dbPath) args.push('--db', dbPath)
    try {
      proc = spawn(pythonPath, args, {
        stdio: 'ignore',
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
        },
      })
      proc.on('error', (err) => {
        onLog('warn', `viewer spawn error: ${err?.message || String(err)}`)
        proc = null
      })
      proc.on('exit', () => {
        proc = null
      })
      onLog('info', `readonly viewer listening on http://127.0.0.1:${port}/ (mode=${mode})`)
    } catch (err) {
      onLog('warn', `viewer start failed: ${err?.message || String(err)}`)
      proc = null
    }
  }

  function stop() {
    disposed = true
    const p = proc
    proc = null
    if (p && !p.killed && p.exitCode === null) {
      try {
        p.kill()
      } catch {}
    }
  }

  return { start, stop, url: `http://127.0.0.1:${port}/` }
}
