window.__ModuleLoader__.load({
  id: '@rfdesignbench/dsh-rf-tools',
  factory: (require) => {
    const React = require('react')
    const { Button } = require('@deepseek-ai/dsh-client-ui-primitives')
    const h = React.createElement

    const workflows = [
      {
        title: '建模审核',
        summary: '检查叠层、参数化变量、实体铜/空气盒、端口和求解设置，找出待补条件。',
        label: '写入审核请求',
        prompt: '请审核本会话中的射频模型。使用 RF 工具检查叠层、设计级参数化变量（禁止 $ 工程变量）、实体铜 solve_inside=False、空气盒全实体挖除、Non Model 网格盒与覆铜面重叠及端口与求解设置，区分候选校验与 HFSS 原生审核。缺少模型或版本时先列出缺项，本轮只做审核。',
      },
      {
        title: '物理反馈',
        summary: '复核同次 HFSS 归档，结合 Z11(f)/远场/端口定位异常并提出定向修正。',
        label: '写入反馈请求',
        prompt: '请用 RF 工具复核本会话的最新有效 HFSS 结果。核对同次 AEDT 与 Touchstone，检查复阻抗 Z11(f)、端口参考面、多端口激励相位与最差频点，分开记录证据与单变量修正假设。缺少有效归档时先列出缺项，本轮不提交重新求解。',
      },
      {
        title: '论文复现',
        summary: '核对论文图注尺寸定义、叠层与多频/远场设置，区分照录基线与工程修正。',
        label: '写入复现请求',
        prompt: '请核对目标 IEEE 论文的图注几何定义（如 45° 切角、对称中心、叠层与端口形式）、采用设计级变量与短 ASCII 求解路径、配置覆铜面 is_model=False 局部加密与多端口阵列 edit_sources，并对比照录基线与工程修正后的全波 Z11/S 参数及圆极化扫频结果。',
      },
      {
        title: 'M1-M4 门禁与诊断',
        summary: '用 rf_m1_validity_gate、rf_m2_diagnose 与 rf_m3_eval_audit 严格分离三层有效性并审计原子因果声明。',
        label: '写入 M1-M4 请求',
        prompt: '请调用 rf_m4_list_devices 查看 7 款非阵列 v4 器件状态，使用 rf_m1_validity_gate 分离 model_validity / physical_consistency / spec_compliance（UNKNOWN 绝不转 PASS），调用 rf_m2_diagnose 生成可证伪预测，并用 rf_m3_eval_audit 校验证据引用。',
      },
    ]

    const muted = { margin: 0, color: 'var(--dsw-alias-label-secondary)', overflowWrap: 'anywhere' }

    function apply(ctx) {
      const workbenches = ctx.desktopWorkbenches

      function ownedSession() {
        if (!workbenches.isActive()) return null
        const id = workbenches.currentSession()
        return id && workbenches.ownsSession(id) ? id : null
      }

      function subscribe(listener) {
        const disposers = [workbenches.subscribe(listener), ctx.sessions.list.subscribe(listener)]
        return () => disposers.forEach(dispose => dispose())
      }

      function writeDraft(sessionId, prompt) {
        if (!sessionId || ownedSession() !== sessionId) return false
        const scope = ctx.sessions.scope(sessionId)
        if (!scope) return false
        const input = ctx.conversation.input.for(scope)
        const snapshot = input.state.getSnapshot()
        if (snapshot.occurrences?.length || (snapshot.phase && snapshot.phase !== 'plain')) return false
        const existing = snapshot.draft || ''
        input.setDraft(existing.trim() ? `${existing}\n\n${prompt}` : prompt)
        return true
      }

      function Panel() {
        const sessionId = React.useSyncExternalStore(subscribe, ownedSession)
        const [opening, setOpening] = React.useState(false)
        const [status, setStatus] = React.useState(null)

        async function openSession() {
          if (opening || !workbenches.isActive()) return
          setOpening(true)
          try {
            await workbenches.newSession()
          } catch {
            setStatus({ sessionId: null, text: '无法开始对话，请在左侧选择工作区后重试。' })
          } finally {
            setOpening(false)
          }
        }

        function queueDraft(prompt) {
          let written = false
          try {
            written = writeDraft(sessionId, prompt)
          } catch {
            // The host can retire a session binding while the user switches views.
          }
          setStatus({ sessionId, text: written ? '请求已加入对话草稿，可编辑后发送。' : '当前会话暂无法写入草稿，请检查会话和输入后重试。' })
        }

        return h('section', { style: { display: 'grid', gap: '1rem', minWidth: 0 } },
          !sessionId && h(Button, { variant: 'outline', disabled: opening, onClick: openSession }, '开始工作台对话'),
          ...workflows.map(({ title, summary, label, prompt }) => h('section', {
            key: title,
            style: { display: 'grid', justifyItems: 'start', gap: '0.5rem', minWidth: 0 },
          },
          h('h2', { style: { margin: 0, fontSize: '1rem' } }, title),
          h('p', { style: muted }, summary),
          h(Button, { variant: 'outline', disabled: !sessionId, onClick: () => queueDraft(prompt) }, label))),
          h('p', { role: 'status', style: muted }, status?.sessionId === sessionId ? status.text : ''))
      }

      ctx.effect(() => workbenches.register({
        title: 'RF 建模审核与物理反馈',
        description: '在 DSH 对话中审核射频模型，复核 HFSS 证据并形成定向修正。',
        panelTitle: '射频工作流',
        layout: { businessSide: 'right', businessWidth: 0.32 },
      }, Panel))
    }

    return { apply, inject: ['desktopWorkbenches', 'sessions', 'conversation'] }
  },
})
