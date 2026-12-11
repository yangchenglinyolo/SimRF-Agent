import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import vm from 'node:vm'

const source = readFileSync(new URL('./workbench.client.js', import.meta.url), 'utf8')

function start() {
  let loaded
  let registered
  const state = { active: true, session: null, owner: 'rf', starts: 0, draft: '已有草稿', occurrences: [] }
  const results = []
  const Button = function Button() {}
  const modules = {
    react: {
      createElement: (type, props, ...children) => ({ type, props, children }),
      useState: defaultValue => [defaultValue, () => {}],
      useSyncExternalStore: (_subscribe, snapshot) => snapshot(),
    },
    '@deepseek-ai/dsh-client-ui-primitives': { Button },
  }
  vm.runInNewContext(source, { window: { __ModuleLoader__: { load: item => { loaded = item } } } })
  assert.equal(loaded.id, '@rfdesignbench/dsh-rf-tools')
  loaded.factory(name => modules[name]).apply({
    effect(apply) { apply() },
    desktopWorkbenches: {
      register(descriptor, Component) { registered = { descriptor, Component } },
      isActive: () => state.active,
      currentSession: () => state.session,
      ownsSession: id => id === state.owner,
      newSession: async () => { state.starts++ },
    },
    sessions: { scope: id => ({ id }) },
    conversation: { input: { for: scope => ({
      state: { getSnapshot: () => state },
      setDraft: value => { results.push({ id: scope.id, value }) },
    }) } },
  })
  function buttons() {
    const list = []
    const visit = node => {
      if (node?.type === Button) list.push(node)
      node?.children?.forEach(visit)
    }
    visit(registered.Component())
    return list
  }
  return { state, results, buttons, descriptor: registered.descriptor }
}

test('native workbench exposes actions and lets the host start a conversation', async () => {
  const { state, buttons, descriptor } = start()
  assert.equal(descriptor.title, 'RF 建模审核与物理反馈')
  assert.equal(descriptor.layout.businessSide, 'right')
  assert.equal(descriptor.customFrame, undefined)
  const [begin, audit, feedback, repro, m1m4] = buttons()
  assert.equal(audit.props.disabled, true)
  assert.equal(feedback.props.disabled, true)
  assert.equal(repro.props.disabled, true)
  assert.equal(m1m4.props.disabled, true)
  assert.equal(state.starts, 0)
  await begin.props.onClick()
  assert.equal(state.starts, 1)
})

test('workflow actions preserve the existing draft and require owned sessions', () => {
  const { state, results, buttons } = start()
  state.session = state.owner
  const [audit, feedback, repro, m1m4] = buttons()
  audit.props.onClick()
  assert.equal(results[0].id, 'rf')
  assert.match(results[0].value, /^已有草稿\n\n请审核本会话/)
  assert.match(results[0].value, /本轮只做审核/)
  state.occurrences = [{ id: 'attachment' }]
  feedback.props.onClick()
  repro.props.onClick()
  m1m4.props.onClick()
  state.occurrences = []
  state.session = 'unrelated'
  feedback.props.onClick()
  repro.props.onClick()
  m1m4.props.onClick()
  assert.equal(results.length, 1)
  state.session = state.owner
  feedback.props.onClick()
  assert.match(results[1].value, /同次 AEDT 与 Touchstone/)
  repro.props.onClick()
  assert.match(results[2].value, /IEEE 论文/)
  assert.match(results[2].value, /is_model=False/)
  m1m4.props.onClick()
  assert.match(results[3].value, /rf_m1_validity_gate/)
  assert.match(results[3].value, /rf_m3_eval_audit/)
})
