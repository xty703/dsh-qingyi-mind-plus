/**
 * Qingyi-Mind 心智工具注册模块（mind_remember / mind_revise / mind_complete / mind_explain / mind_recall）。
 */
import { metadata, num, sessionIdOf } from './input_helpers.js'

// 仅渲染稳定码与已知词，不拼接 worker 异常、原句或事件详情。
const SAFE_REASONS = new Set(`invalid_belief_id invalid_belief_source invalid_revision_source invalid_supersedes_id
  unsupported_state_value missing_revision_fields unverified_revision unverified_supersession unverified_evidence
  cannot_supersede_self retired_belief_replay empty_proposition missing_restatement no_evidence_span
  event_outside_window source_missing_id source_retracted synthetic_source test_polluted_source future_source
  invalid_source_time source_text_missing source_revision_mismatch empty_quote quote_not_verbatim invalid_offset
  ambiguous_offset ambiguous_quote unknown_match_kind subject_unresolved negation_dropped qualifier_dropped
  question_not_statement tool_completion_needs_receipt unknown_kind missing_object_id missing_content
  missing_recorded_at invalid_occurred_at future_occurrence occurrence_after_record unknown_epistemic_type
  no_scope unsupported_claim no_source_events tool_generation_needs_artifact unknown_tool_claim fiction_not_fact
  fiction_claim not_her_experience inferred_claim belief_layer_not_fact state_needs_expiry expired_state
  statement_not_generalized preference_needs_self_report affection_promise_not_commitment commitment_needs_object
  commitment_needs_acceptance commitment_needs_criteria`.split(/\s+/))

const SAFE_MODIFIERS = new Set(`不 没 别 未 无 非 讨厌 拒绝 可能 也许 大概 应该 听说 好像 似乎 暂时
  今天 今日 昨天 昨日 明天 明日 最近 以前 现在 有时 偶尔 经常 总是 如果 要是 除非 只有 打算 想要`.split(/\s+/))

export function failureText(label, res) {
  const allowed = (values, words) => Array.isArray(values) ? values.filter(v => words.has(v)) : []
  const data = res?.projection ?? res
  const codes = new Set([...allowed(res?.reasons, SAFE_REASONS), ...allowed(data?.reasons, SAFE_REASONS)])
  if (SAFE_REASONS.has(res?.error)) codes.add(res.error)
  const missing = allowed(data?.missing_modifiers, SAFE_MODIFIERS)
  let text = codes.size ? `${label}（${[...codes].join(', ')}）` : label
  if (missing.length && (codes.has('negation_dropped') || codes.has('qualifier_dropped'))) {
    const kind = codes.has('negation_dropped') ? '修饰词' : '限定词'
    text += `：原话含${kind}「${missing.join('」「')}」，请保留或核对日期后重试。`
  }
  return text
}

export function registerMindTools(owner, boundAgent, deps) {
  const {
    cfg,
    worker,
    scopedAgent,
    ensureUserEvent,
    invalidateBeliefContext,
    turnBuffers,
    isCurrent,
  } = deps

  return owner.inject(['tools'], (scope) => {
    if (!scope?.tools || typeof scope.tools.register !== 'function') return

    const reg = (def) => {
      const execute = def.execute
      function allowed(context) {
        try {
          if (!metadata(context)) return false
          const sid = context.sessionId ?? sessionIdOf(context.session ?? context.agent?.session)
          if (!sid || (boundAgent && context.agent !== boundAgent)) return false
          const agent = scopedAgent(sid, context)
          return Boolean(agent && (!boundAgent || boundAgent === agent))
        } catch { return false }
      }
      def.execute = async (args, context) => {
        if (!allowed(context)) return { ok: false, text: '当前会话不可用。' }
        return execute(args, context)
      }
      scope.tools.register(def, { when: allowed })
    }

    reg({
      name: 'mind_remember',
      description:
        '往心智账本里记一条有依据的承诺（commitment）、目标（goal）或信念（belief）。走单一写入者校验，不凭空编造。每条只记一件事且尽量简短（≤80字），避免多件事混写冲淡向量；多件事请在同一轮并行调用多次。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          kind: {
            type: 'string',
            enum: ['commitment', 'goal', 'belief'],
            description: '要记的类型：commitment（答应用户的事/约定）、goal（目标/待办）、belief（确认过的事实或规矩）。',
          },
          text: { type: 'string', description: '具体内容。单条只记一件完整的事（尽量≤80字，同一件事的完整因果和配套参数别拆碎），不要把多件无关事项塞成一条大总结。' },
          source_event_id: { type: 'string', description: '已有来源事件 ID（evt_...）。信念需引用用户消息或成功的工具结果。' },
          quote: { type: 'string', description: '用户逐字原话。未给事件 ID 时从近期对话查找，未匹配只记为未核实推测。' },
          source_text: { type: 'string', description: '背景说明，不能作为用户原话的证明。' },
          supersedes_id: { type: 'string', description: '仅 belief 可选：明确被新事实取代的旧信念 ID（bel_...）。' },
          due_hours: { type: 'number', description: '仅 commitment 可选：多少小时后到期。' },
        },
        required: ['kind', 'text'],
      },
      output: {
        schema: {
          type: 'object',
          properties: {
            ok: { type: 'boolean' }, text: { type: 'string' }, belief_id: { type: 'string' },
            superseded_ids: { type: 'array', items: { type: 'string' } },
          },
        },
        render: (_args, value) => [{ type: 'text', text: value?.text ?? '记录失败。' }],
      },
      async execute(args, context) {
        const kind = String(args?.kind || '').trim()
        const text = String(args?.text || '').trim()
        const source = {
          source_event_id: String(args?.source_event_id || '').trim(),
          source_text: args?.source_text || '',
          session_scope: cfg.sessionScope,
        }
        if (!text) return { ok: false, text: '内容不能为空。' }
        try {
          if (!source.source_event_id) await ensureUserEvent(args, context)
          if (kind === 'commitment') {
            const dueTs = Number.isFinite(Number(args?.due_hours)) && Number(args.due_hours) > 0
              ? Date.now() / 1000 + Number(args.due_hours) * 3600
              : null
            const res = await worker.call('add_commitment', { text, due_ts: dueTs, ...source }, cfg.writeTimeoutMs)
            if (res?.ok) invalidateBeliefContext()
            const cid = res?.projection?.object_ids?.commitment || ''
            return { ok: Boolean(res?.ok), text: res?.ok ? `已记下承诺 [${cid}]：${text}` : failureText('未写入', res) }
          }
          if (kind === 'goal') {
            const res = await worker.call('add_goal', { text, ...source }, cfg.writeTimeoutMs)
            if (res?.ok) invalidateBeliefContext()
            return { ok: Boolean(res?.ok), text: res?.ok ? `已记下目标 [${res.goal_id}]：${text}` : failureText('写入目标失败', res) }
          }
          if (kind !== 'belief') return { ok: false, text: '未知记录类型。' }
          const res = await worker.call(
            'commit_belief',
            {
              proposition: text,
              quote: args?.quote || '',
              supersedes_id: String(args?.supersedes_id || '').trim(),
              ...source,
            },
            cfg.writeTimeoutMs,
          )
          const bid = res?.projection?.object_ids?.belief || ''
          const replaced = res?.superseded_ids || []
          const similar = res?.similar_active_beliefs || []
          const reminder = res?.needs_review
            ? '\n\n待核实：当前证据不足以唯一确定被替代的旧值，已保留原记录。'
            : similar.length
            ? '\n\n注意：库里已有相似现役旧事实。若确认已被新事实替代，请立刻调用 mind_revise 修订，或用 mind_remember 传 supersedes_id 标记旧事实过时。若可并存，请忽略。\n' +
              similar.map(({ id, proposition }) => `- [${id}] ${proposition.replace(/[\r\n]+/g, ' ')}`).join('\n')
            : ''
          if (res?.ok) invalidateBeliefContext()
          return {
            ok: Boolean(res?.ok),
            belief_id: bid,
            superseded_ids: replaced,
            text: res?.ok
              ? (res?.provenance_kind === 'assistant_inference'
                  ? `已记下助手推测（未核实） [${bid}]：${text}`
                  : `已落账信念 [${bid}]：${text}`) +
                (replaced.length ? `（已替代旧信念 ${replaced.join(', ')}）` : '') + reminder
              : failureText('未通过核实', res),
          }
        } catch {
          return { ok: false, text: '心智引擎暂不可用，请稍后重试。' }
        }
      },
    })

    reg({
      name: 'mind_revise',
      description: '修订一条已有信念（bel_...），保留完整历史修订链和逐字证据出处。当用户的习惯、事实或约定发生变化时优先用此工具更新旧信念。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          belief_id: { type: 'string', description: '要修订的旧信念 ID（bel_...）。' },
          new_text: { type: 'string', description: '修订后的新事实表述。' },
          reason: { type: 'string', description: '修订原因（简短明确）。' },
          source_event_id: { type: 'string', description: '新事实的来源事件 ID（evt_...），可选。' },
          quote: { type: 'string', description: '支持修订的用户逐字原话。' },
          source_text: { type: 'string', description: '背景说明，可选。' },
        },
        required: ['belief_id', 'new_text', 'reason'],
      },
      output: {
        schema: {
          type: 'object',
          properties: {
            ok: { type: 'boolean' }, text: { type: 'string' },
            belief_id: { type: 'string' }, revision_id: { type: 'string' },
          },
        },
        render: (_args, value) => [{ type: 'text', text: value?.text ?? '修订失败。' }],
      },
      async execute(args, context) {
        const belief_id = String(args?.belief_id || '').trim()
        const new_text = String(args?.new_text || '').trim()
        const reason = String(args?.reason || '').trim()
        if (!belief_id || !new_text || !reason) return { ok: false, text: '请提供信念 ID、新内容和修订原因。' }
        try {
          if (!String(args?.source_event_id || '').trim()) await ensureUserEvent(args, context)
          const res = await worker.call('revise_belief', {
            belief_id, new_text, reason, session_scope: cfg.sessionScope,
            source_event_id: String(args?.source_event_id || '').trim(),
            quote: args?.quote || '', source_text: args?.source_text || '',
          }, cfg.writeTimeoutMs)
          if (!res?.ok) return { ok: false, text: failureText('修订失败', res) }
          invalidateBeliefContext()
          const label = res.provenance_kind === 'assistant_inference' ? '已修订助手推测（未核实）' : '已修订信念'
          return { ok: true, belief_id, revision_id: res.revision_id, text: `${label} [${belief_id}]：${new_text}` }
        } catch {
          return { ok: false, text: '修订结果未确认，请先核对记录。' }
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
          if (res?.ok) invalidateBeliefContext()
          return {
            ok: Boolean(res?.ok),
            text: res?.ok
              ? `已更新 [${res.id}] 为 ${res.status}：${res.text}`
              : res?.error && res.error !== 'not_found'
                ? `更新失败 [${args?.id}]：${res.error}`
                : `未找到对象：${args?.id}`,
          }
        } catch {
          return { ok: false, text: '心智引擎暂不可用' }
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
            { session_scope: cfg.sessionScope, query: String(args?.query || '').trim(), limit: num(args?.limit, 3, 1, 8) },
            cfg.writeTimeoutMs,
          )
          const chains = res?.chains || []
          if (!chains.length) return { ok: true, text: `没查到与「${args?.query}」相关的信念证据链。` }
          const lines = chains.map((c) => {
            const spanStr = (c.spans || []).map((s) => {
              const label = s.match_kind === 'assistant_note' ? '助手推测（未核实）' : '原句'
              return `${label}[${s.event_id}]:「${s.quote.slice(0, 80)}」`
            }).join('；')
            const revStr = (c.revisions || []).length
              ? `修订 ${c.revisions.length} 次（最近理由：${c.revisions.at(-1).reason || '无'}）`
              : '未修订'
            return `- [${c.belief_id}] (${c.status}, ${c.source}, ${c.last_ts}) ${c.proposition}\n  证据: ${spanStr || '无逐字 span'} | ${revStr}`
          })
          return { ok: true, text: lines.join('\n') }
        } catch {
          return { ok: false, text: '查询失败' }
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
      async execute(args, context) {
        try {
          const sid = context?.sessionId || sessionIdOf(context?.session ?? context?.agent?.session)
          const req = turnBuffers.get(sid)?.request
          const seen = req?.injected && isCurrent(req) ? req.result.attention_ids : []
          const res = await worker.call(
            'prepare_context',
            {
              user_text: String(args?.query || '').trim(),
              session_scope: cfg.sessionScope,
              recall_budget: num(args?.budget, 5, 1, 10),
              attention_budget: 6,
              max_chars: 2400,
              compact_recall: true,
              seen_attention_ids: seen,
              include_emotion: false,
              apply_session_cooldown: false,
            },
            cfg.writeTimeoutMs,
          )
          return { ok: true, text: res?.context_text || '当前没有命中的记忆线索或未完成承诺。' }
        } catch {
          return { ok: false, text: '检索暂不可用' }
        }
      },
    })
  })
}
