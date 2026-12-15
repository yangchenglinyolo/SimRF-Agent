import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
const { defineTool } = await import(pathToFileURL(join(process.env.RF_DSH_ROOT, 'packages/core/tools/src/index.ts')).href)
export const name = 'rf-benchmark-observation'
export const inject = ['tools']
export function apply(ctx) {
  const tool = 'rf_observe_baseline'
  const observation = JSON.parse(process.env.RF_BLINDED_OBSERVATION)
  ctx.tools.guard(exec => exec.name === tool ? undefined : 'BENCHMARK_CAPABILITY_DENIED')
  ctx.tools.register(defineTool({
    name: tool, description: 'Read the permitted HFSS observation of the starting coupler. Takes no arguments.',
    parameters: {},
    output: {schema: {type: 'object', additionalProperties: true}, presentationMeta: (_args, result) => result,
      render: (_args, result) => [{type:'text', text:JSON.stringify(result)}]},
    async execute() {return observation}
  }))
}
