import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const { defineTool } = await import(pathToFileURL(join(process.env.RF_DSH_ROOT, 'packages/core/tools/src/index.ts')).href)
const root = fileURLToPath(new URL('../', import.meta.url))
const wire = 'rf_query_knowledge'
const fields = ['id','revision','title','layer','kind','status','summary','use','scope','source','locator',
  'source_sha256','current_device_performance_evidence']
export const name = 'rf-knowledge-read-only'
export const inject = ['tools']

async function approvedRequest() {
  const bytes = await readFile(process.env.RF_KNOWLEDGE_REQUEST)
  if (createHash('sha256').update(bytes).digest('hex') !== process.env.RF_KNOWLEDGE_REQUEST_SHA256)
    throw new Error('KNOWLEDGE_POLICY: retrieval request changed')
  return JSON.parse(bytes)
}

function search(request, signal) {
  return new Promise((resolve, reject) => {
    const proc = execFile(process.env.RF_BACKEND_PYTHON, ['-X','utf8','-B','-m','rf_agent.knowledge'],
      { cwd:root, windowsHide:true, shell:false, encoding:'utf8', timeout:45000, maxBuffer:16*1024*1024, signal },
      (err, stdout) => {
        if (err) return reject(err)
        try {
          const response = JSON.parse(stdout)
          if (response.status !== 'OK') throw new Error(JSON.stringify(response))
          resolve(response)
        } catch (cause) { reject(cause) }
      })
    proc.stdin.on('error', reject)
    proc.stdin.end(JSON.stringify(request))
  })
}

export async function apply(ctx) {
  const issued = await approvedRequest()
  ctx.tools.guard(exec => exec.name === wire ? undefined : 'KNOWLEDGE_POLICY: only verified offline retrieval is available')
  ctx.tools.register(defineTool({
    name:wire,
    description:'Read citable RF reference cards for the authorized query. The cards support hypotheses and methods. Current hardware performance requires separately verified HFSS artifacts.',
    parameters:{query:{type:'string',required:true,enum:[issued.query],description:'Exact search query in the user request.'}},
    output:{
      schema:{type:'object',additionalProperties:true},
      presentationMeta:(_args,result)=>result,
      render:(_args,result)=>[{type:'text',text:JSON.stringify({
        match_status:result.match_status,
        cards:result.cards.map(c=>({...Object.fromEntries(fields.map(k=>[k,c[k]])),notice:c.details.notice ?? null})),
      })}],
    },
    async execute(args, exec) {
      const request = await approvedRequest()
      if (Object.keys(args).length !== 1 || args.query !== request.query)
        throw new Error('KNOWLEDGE_POLICY: query or filters differ from authorized request')
      const result = await search(request, exec.signal)
      exec.concludeTurn()
      return result
    },
  }))
}
