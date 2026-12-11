import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

// Resolve the DSL from the same pinned DSH tree as the live Agent Loop.
const toolsModule = join(process.env.RF_DSH_ROOT, 'packages/core/tools/src/index.ts')
const { defineTool } = await import(pathToFileURL(toolsModule).href)
const runFile = promisify(execFile)
const backend = fileURLToPath(new URL('./evaluate_sparameters.py', import.meta.url))
const wireName = 'rf_evaluate_sparameters'
export const name = 'rf-read-only-tools'
export const inject = ['tools']

export function apply(ctx) {
  // Global within this dedicated RF profile. A newly added tool is denied by default.
  ctx.tools.guard(exec => exec.name === wireName ? undefined : 'RF_READ_ONLY_POLICY: writing and other tools are disabled in this RF profile')
  ctx.tools.register(defineTool({
    name: wireName,
    description: 'rf.evaluate_sparameters: read a registered HFSS simulation and evaluate its S parameters.',
    parameters: {
      simulation_id: { type: 'string', required: true, description: 'Registered simulation result ID.' },
      design_id: { type: 'string', required: true, description: 'Registered design ID.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: true, properties: {
        status: {type: 'string', const: 'OK', required: true},
        passed: {type: 'boolean', required: true},
        feedback_report: {type: 'object', additionalProperties: true, required: true},
      } },
      presentationMeta: (_args, result) => result,
      render: (_args, result) => [{type: 'text', text: JSON.stringify({
        status: result.status, verdict: result.passed ? 'PASS' : 'FAIL',
        model_path: result.model_path, touchstone_path: result.touchstone_path,
        constraint_violations: result.constraint_violations,
      })}],
    },
    async execute(args, exec) {
      if (Object.keys(args).length !== 2 || !args.simulation_id.trim() || !args.design_id.trim())
        throw new Error('INVALID_INPUT: expected exactly two non-empty IDs')
      const { stdout } = await runFile(process.env.RF_BACKEND_PYTHON,
        ['-B', backend, '--', args.simulation_id, args.design_id],
        { windowsHide: true, shell: false, signal: exec.signal, timeout: 30000, encoding: 'utf8' })
      const response = JSON.parse(stdout)
      if (response.status !== 'OK') throw new Error(JSON.stringify(response))
      return response
    },
  }))
}
