import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../../', import.meta.url))
const bundledPython = join(homedir(), 'aris-mcp', 'pyaedt-mcp-venv', 'python.exe')
const python = process.env.RF_BACKEND_PYTHON || process.env.RFDESIGNBENCH_HFSS_PYTHON
  || (existsSync(bundledPython) ? bundledPython : 'python')
const archiveRoot = process.env.RF_BLIND_SANDBOX === '1'
  ? (process.env.RF_BLIND_TRIAL_ROOT?.trim()
      ? resolve(root, process.env.RF_BLIND_TRIAL_ROOT.trim())
      : join(root, 'runs', 'rf_agent', 'm4_t'))
  : join(root, 'runs', 'rf_agent')
const writeRoots = {
  queue: join(root, 'runs', 'rf_jobs'),
  archive: archiveRoot,
  staged: join(archiveRoot, 'staged'),
  audit: process.env.RF_BLIND_SANDBOX === '1' ? archiveRoot : join(root, 'runs', 'rf_model_audits'),
  case_catalog: join(root, 'hub', 'rag'),
  solver: resolve(process.env.RF_SOLVER_WORK_DIR || 'C:/hfss_work/rfa'),
}

export const name = 'rf-agent-tools'
export const inject = ['tools', 'sandboxPolicy']

function toolError(code, message, retryable = false) {
  return new Error(JSON.stringify({ code, field: null, message, retryable }))
}

function backend(args, payload, signal) {
  return new Promise((accept, reject) => {
    const child = execFile(python, ['-X', 'utf8', '-B', '-m', 'rf_agent.capabilities', ...args],
      { cwd: root, windowsHide: true, shell: false, signal, timeout: 60000, maxBuffer: 8 * 1024 * 1024, encoding: 'utf8' },
      (error, stdout, stderr) => {
        let response
        try { response = JSON.parse(stdout) }
        catch {
          const hint = (stderr || '').trim().split(/\r?\n/).slice(-1)[0]?.slice(0, 120)
          const suffix = hint ? ` (${hint})` : ''
          return reject(error
            ? toolError('RF_BACKEND_UNAVAILABLE', 'RF backend did not return a receipt. Retry submissions with the same request_id.' + suffix, true)
            : toolError('INVALID_RESULT', 'The RF backend did not return valid JSON' + suffix))
        }
        if (response?.ok === false) {
          return reject(new Error(JSON.stringify(response.error)))
        }
        if (error) return reject(toolError('RF_BACKEND_UNAVAILABLE', 'RF backend process did not complete', true))
        accept(response)
      })
    // An early interpreter exit can close stdin before its error reaches the callback.
    child.stdin.on('error', err => { if (err.code !== 'EPIPE') reject(err) })
    child.stdin.end(payload === undefined ? undefined : JSON.stringify(payload))
  })
}

function inside(rootDir, target) {
  const suffix = relative(rootDir, target)
  return !isAbsolute(suffix) && suffix !== '..' && !suffix.startsWith('..' + sep)
}

function submissionsAllowed(ctx, agent, spec) {
  if (!spec.enabled || !agent?.session) return false
  const policy = ctx.sandboxPolicy.resolve({ session: agent.session })
  if (policy.mode === 'danger-full-access') return true
  if (policy.mode !== 'workspace-write') return false
  const writable = [policy.workspaceRoot, ...(policy.additionalWritableRoots ?? [])]
  return spec.writeRoots.every(target => writable.some(dir => dir && inside(dir, writeRoots[target])))
}

// The catalog provides the same schemas and write classifications as MCP and CLI.
const catalog = await backend(['--catalog'])
if (!Array.isArray(catalog) || catalog.some(spec => !Array.isArray(spec.writeRoots)
    || spec.writeRoots.some(key => !Object.hasOwn(writeRoots, key)))) {
  throw toolError('INVALID_RESULT', 'Invalid RF tool catalog')
}

// JSON Schema permits scalar const/enum without type. Stock DSH requires the
// explicit scalar type, including on discriminator fields nested in oneOf.
function dshSchema(schema) {
  const { minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf, pattern, minLength, maxLength,
    minItems, maxItems, uniqueItems, ...converted } = schema
  const limits = Object.entries({ minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf, minLength, maxLength,
    minItems, maxItems, uniqueItems }).filter(([, value]) => value !== undefined)
  if (limits.length) {
    const details = limits.map(([key, value]) => key + '=' + value).join(', ')
    converted.description = [schema.description, details].filter(Boolean).join('. ')
  }
  if (!schema.type && !schema.oneOf && (Object.hasOwn(schema, 'const') || schema.enum)) {
    const values = Object.hasOwn(schema, 'const') ? [schema.const] : schema.enum
    const kinds = new Set(values.map(value => value === null ? 'null' : typeof value))
    if (kinds.size !== 1 || kinds.has('object')) throw toolError('INVALID_RESULT', 'Unsupported RF scalar schema')
    converted.type = [...kinds][0]
  }
  if (Array.isArray(schema.type)) {
    const types = [...new Set(schema.type)]
    if (types.length === 1) return dshSchema({ ...schema, type: types[0] })
    const {
      type: _t, properties, required, additionalProperties, items, enum: enumVals, const: constVal, ...annotations
    } = converted
    const convertedProps = properties
      ? Object.fromEntries(Object.entries(properties).map(([key, field]) => [key, dshSchema(field)]))
      : undefined
    const convertedItems = items ? dshSchema(items) : undefined
    return {
      ...annotations,
      oneOf: types.map(t => {
        const branch = { type: t }
        if (t === 'object') {
          if (convertedProps) branch.properties = convertedProps
          if (required !== undefined) branch.required = required
          if (additionalProperties !== undefined) branch.additionalProperties = additionalProperties
        } else if (t === 'array' && convertedItems) {
          branch.items = convertedItems
        } else if (t !== 'null') {
          if (enumVals !== undefined) {
            const filtered = enumVals.filter(v => (t === 'integer' ? Number.isInteger(v) : typeof v === t))
            if (filtered.length) branch.enum = filtered
          }
          if (constVal !== undefined && (t === 'integer' ? Number.isInteger(constVal) : typeof constVal === t)) {
            branch.const = constVal
          }
        }
        return branch
      }),
    }
  }
  if (schema.properties) {
    converted.properties = Object.fromEntries(Object.entries(schema.properties).map(([key, field]) => [key, dshSchema(field)]))
  }
  if (schema.items) converted.items = dshSchema(schema.items)
  if (schema.oneOf) converted.oneOf = schema.oneOf.map(dshSchema)
  return converted
}

export function apply(ctx) {
  const allowedRaw = String(process.env.RF_BLIND_ALLOWED_TOOLS || '').trim()
  const allowedTools = allowedRaw
    ? new Set(allowedRaw.split(',').map(name => name.trim()).filter(Boolean))
    : null
  for (const spec of catalog) {
    if (allowedTools && !allowedTools.has(spec.name)) continue
    const submit = spec.writeRoots.length > 0
    // Use DSH's raw JSON Schema registration to retain the exact geometry schema.
    // The shared Python entry point validates all arguments before touching the queue.
    ctx.tools.register({
      name: spec.name,
      description: spec.description,
      parameters: dshSchema(spec.inputSchema),
      output: {
        schema: dshSchema(spec.outputSchema),
        render: (_args, value) => {
          // The native Session retains the full worksheet. The model only needs the
          // candidate geometry and its provenance to choose its next tool.
          const message = spec.name === 'rf_synthesize_geometry'
            ? { status: value.status, notice: value.notice, geometry_ir: value.geometry_ir,
                reference_run_id: value.reference_run_id, reference_model: value.reference_artifacts.model.path,
                reference_touchstone: value.reference_artifacts.touchstone.path }
            : value
          return [{ type: 'text', text: JSON.stringify(message) }]
        },
        presentationMeta: (_args, value) => value,
      },
      async execute(args, exec) {
        if (submit && !submissionsAllowed(ctx, exec.agent, spec)) {
          throw toolError('RF_JOB_WRITE_DENIED', 'The host or DSH session has not authorized RF job submission')
        }
        const response = await backend([], { name: spec.name, arguments: args }, exec.signal)
        if (response?.ok !== true || !response.result || typeof response.result !== 'object') {
          throw toolError('INVALID_RESULT', 'Invalid RF capability result')
        }
        return response.result
      },
    }, submit ? { when: ({ agent }) => submissionsAllowed(ctx, agent, spec) } : {})
  }
}
