import test from 'node:test'
import assert from 'node:assert/strict'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
// The host must enable a write scope before the DSH sandbox can further restrict
// it. This test only inspects admission and exercises a denied dispatch.
process.env.RF_TOOL_WRITE_SCOPE = 'dsh_plugin_permission_test'
process.env.RF_TOOL_SOLVE_BUDGET = '0'
const { apply } = await import('./rf-agent.mjs')

test('write tools honor DSH workspace roots at admission and recheck permission at dispatch', async () => {
  const project = fileURLToPath(new URL('../../../', import.meta.url))
  const solverDir = resolve('C:/hfss_work/rfa')
  const tools = new Map()
  const ctx = {
    tools: { register(tool, options) { tools.set(tool.name, { tool, options }) } },
    sandboxPolicy: { resolve({ session }) { return session } },
  }
  apply(ctx)
  assert.equal(tools.size, 26)
  assert.deepEqual(tools.get('rf_size_device').tool.output.schema.properties.status, { type: 'string', const: 'CANDIDATE' })
  assert.equal(tools.get('rf_job_status').tool.output.schema.properties.state.type, 'string')
  const shortStubSchema = tools.get('rf_submit_a_short_match').tool.parameters.properties.stub_length_mm
  assert.equal(shortStubSchema.multipleOf, undefined)
  assert.match(shortStubSchema.description, /multipleOf=0\.5/)
  const interPowerSchema = tools.get('rf_dual_hybrid_coverage').tool.parameters.properties.intermediate_power
  assert.equal(interPowerSchema.exclusiveMaximum, undefined)
  assert.match(interPowerSchema.description, /exclusiveMaximum=1/)
  for (const geometry of tools.get('rf_submit_build').tool.parameters.properties.geometry.oneOf) {
    assert.equal(geometry.properties.topology.type, 'string')
    assert.equal(geometry.properties.units.type, 'string')
  }
  const readOnlyTools = [
    'rf_list_devices', 'rf_design_turn', 'rf_size_device', 'rf_list_runs', 'rf_get_run',
    'rf_validate_geometry', 'rf_synthesize_geometry', 'rf_job_status',
    'rf_query_knowledge', 'rf_find_cases', 'rf_get_case', 'rf_plan_tandem_coupon',
    'rf_dual_hybrid_feedback', 'rf_dual_hybrid_coverage',
    'rf_m4_list_devices', 'rf_m1_validity_gate', 'rf_m2_diagnose', 'rf_m3_eval_audit',
  ]
  for (const name of readOnlyTools) {
    assert.equal(tools.get(name).options.when, undefined)
  }
  const writeTools = [
    'rf_submit_build', 'rf_submit_repair', 'rf_submit_design', 'rf_submit_model_audit',
    'rf_submit_a_short_match', 'rf_m4_submit_reproduce', 'rf_m4_submit_audit_3d', 'rf_m4_submit_trial',
  ]
  for (const name of writeTools) {
    const { tool, options } = tools.get(name)
    const writable = { agent: { session: { mode: 'workspace-write', workspaceRoot: project,
      additionalWritableRoots: [solverDir] } } }
    assert.equal(options.when(writable), true)
    assert.equal(options.when({}), false)
    assert.equal(options.when({ agent: { session: { mode: 'workspace-write', workspaceRoot: project } } }), false)
    const narrowRoots = [solverDir, join(project, 'runs', 'rf_jobs'), join(project, 'runs', 'rf_agent'), join(project, 'hub', 'rag')]
    assert.equal(options.when({ agent: { session: { mode: 'workspace-write', workspaceRoot: solverDir,
      additionalWritableRoots: narrowRoots } } }), ['rf_submit_build', 'rf_submit_repair', 'rf_submit_a_short_match', 'rf_m4_submit_reproduce', 'rf_m4_submit_trial'].includes(name))
    assert.equal(options.when({ agent: { session: { mode: 'workspace-write', workspaceRoot: join(project, 'runs_backup'),
      additionalWritableRoots: [solverDir] } } }), false)
    writable.agent.session.mode = 'read-only'
    assert.equal(options.when(writable), false)
    await assert.rejects(tool.execute({}, writable), /RF_JOB_WRITE_DENIED/)
  }
})

test('read-only device inventory and sizing use per-topology schemas and port counts', async () => {
  const tools = new Map()
  apply({ tools: { register(tool) { tools.set(tool.name, tool) } } })
  const getDevices = await tools.get('rf_list_devices').execute({}, {})
  assert.deepEqual(getDevices.devices.map(f => f.device).sort(),
    ['branchline', 'quarter_wave_transformer', 'rat_race', 'single_stub', 'wilkinson', 'wilkinson_1to4'])
  const stub = getDevices.devices.find(f => f.device === 'single_stub')
  assert.deepEqual(stub.operations, ['size', 'validate_geometry'])
  const size = tools.get('rf_size_device')
  for (const family of getDevices.devices) {
    const args = { device: family.device, f0_ghz: 5 }
    if (family.ports === 2) args.load_ohm = 100
    const result = await size.execute(args, {})
    assert.equal(result.status, 'CANDIDATE')
    assert.equal(result.f0_ghz, 5)
    assert.equal(result.native_template_matches_inputs, false)
    assert.equal(Object.keys(result.port_roles).length, family.ports)
  }
  await assert.rejects(size.execute({ device: 'quarter_wave_transformer' }, {}), error => {
    const info = JSON.parse(error.message)
    return info.code === 'INVALID_INPUT' && info.field === 'load_ohm' && info.retryable === false
  })
  await assert.rejects(size.execute({ device: 'rat_race', f0_ghz: 1e-320 }, {}), error => {
    return JSON.parse(error.message).code === 'INVALID_INPUT'
  })
  const nativeDevices = getDevices.devices.filter(f => f.operations.includes('build')).map(f => f.device)
  assert.deepEqual(nativeDevices, ['branchline', 'wilkinson', 'wilkinson_1to4', 'rat_race', 'quarter_wave_transformer'])
  assert.deepEqual(tools.get('rf_get_run').parameters.properties.device.enum, nativeDevices)
  assert.deepEqual(tools.get('rf_submit_design').parameters.properties.device.enum, nativeDevices)
})

test('one RF workflow tool preserves confirmed facts and advances continuation', async () => {
  const tools = new Map()
  apply({ tools: { register(tool) { tools.set(tool.name, tool) } } })
  const design = tools.get('rf_design_turn')
  const first = await design.execute({ message: '参考 1995 年论文，设计低剖面宽带天线。' }, {})
  assert.equal(first.stage, 'draft')
  assert.equal(first.draft.frequency_ghz, null)
  assert.equal(first.draft.stackup, '')
  const next = await design.execute({ message: '继续', state: first.state }, {})
  assert.notEqual(next.reply, first.reply)
  assert.deepEqual(next.state.turns, [...first.state.turns, '继续'])
  assert.equal(next.geometry_ir, null)
  assert.equal(next.job, undefined)
})

test('M1-M4 tools list exact 7 non-array devices and enforce strict claim grounding', async () => {
  const tools = new Map()
  apply({ tools: { register(tool) { tools.set(tool.name, tool) } } })
  const listed = await tools.get('rf_m4_list_devices').execute({}, {})
  assert.equal(listed.total_devices, 7)
  assert.equal(listed.excluded_array_devices.length, 4)
  for (const dev of listed.devices) {
    assert.ok(!listed.excluded_array_devices.includes(dev.device_id))
  }
})

test('RF_BLIND_ALLOWED_TOOLS hides unlisted tools such as rf_m4_list_devices', () => {
  const prev = process.env.RF_BLIND_ALLOWED_TOOLS
  process.env.RF_BLIND_ALLOWED_TOOLS = 'rf_m1_validity_gate,rf_m4_submit_trial'
  try {
    const tools = new Map()
    apply({ tools: { register(tool) { tools.set(tool.name, tool) } } })
    assert.equal(tools.has('rf_m1_validity_gate'), true)
    assert.equal(tools.has('rf_m4_submit_trial'), true)
    assert.equal(tools.has('rf_m4_list_devices'), false)
    assert.equal(tools.size, 2)
  } finally {
    if (prev === undefined) delete process.env.RF_BLIND_ALLOWED_TOOLS
    else process.env.RF_BLIND_ALLOWED_TOOLS = prev
  }
})
