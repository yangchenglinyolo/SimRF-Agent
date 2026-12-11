import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const { defineTool } = await import(pathToFileURL(join(process.env.RF_DSH_ROOT, 'packages/core/tools/src/index.ts')).href)
const roleTools = {
  Planner: 'rf_plan_design',
  Builder: 'rf_prepare_baseline',
  Diagnostician: 'rf_diagnose_failed_constraints',
  Repair: 'rf_request_repair_solve',
}
export const name = 'rf-design-role'
export const inject = ['tools']

export function apply(ctx) {
  // Issued by the controller from the current state, never from model arguments.
  const ticket = JSON.parse(process.env.RF_ROLE_TICKET)
  const tool = roleTools[ticket.role]
  if (!tool || !Array.isArray(ticket.choices) || !ticket.choices.length) throw new Error('Invalid design role')
  ctx.tools.guard(exec => exec.name === tool ? undefined : 'RF_ROLE_POLICY: capability outside current role')
  ctx.tools.register(defineTool({
    name: tool,
    description: 'Submit one evidence-based action from the provided choices to the RF controller.',
    parameters: {
      choice: {type: 'string', required: true, enum: ticket.choices, description: 'One exact action ID.'},
      rationale: {type: 'string', required: true, description: 'One concise reason based on the current task or supplied HFSS evidence.'},
    },
    output: {
      schema: {type: 'object', additionalProperties: true},
      presentationMeta: (_args, result) => result,
      render: (_args, result) => [{type:'text', text: JSON.stringify({status:result.status, choice:result.choice})}],
    },
    async execute(args, exec) {
      if (Object.keys(args).length !== 2 || !args.rationale.trim() || args.rationale.length > 1800)
        throw new Error('Expected only an allowed choice and a concise reason')
      // The handoff itself completes this specialist's turn; another decision
      // needs a new ticket, scope, and HFSS evidence.
      exec.concludeTurn()
      return {status:'queued', role:ticket.role, operation:tool, choice:args.choice, rationale:args.rationale,
        packet_sha256:ticket.packet_sha256, predecessor_sha256:ticket.predecessor_sha256}
    },
  }))
}
