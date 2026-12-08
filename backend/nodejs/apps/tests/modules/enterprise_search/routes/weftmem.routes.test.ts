import 'reflect-metadata'
import { expect } from 'chai'
import sinon from 'sinon'
import { Container } from 'inversify'
import { readFileSync } from 'fs'
import { join } from 'path'
import yaml from 'js-yaml'
import { createWeftmemRouter } from '../../../../src/modules/enterprise_search/routes/weftmem.routes'
import { AuthMiddleware } from '../../../../src/libs/middlewares/auth.middleware'
import { AppConfig } from '../../../../src/modules/tokens_manager/config/config'
import { NotFoundError } from '../../../../src/libs/errors/http.errors'

/**
 * The memory viewer's routes: each one relays a GET to the query service with
 * the caller's own token, and every one is in the published spec (the spec
 * documents nothing the gateway does not serve).
 */

const SPEC = join(__dirname, '..', '..', '..', '..', 'src', 'modules', 'api-docs', 'pipeshub-openapi.yaml')

type Operation = {
  operationId?: string
  security?: Record<string, string[]>[]
  'x-pipeshub-sdk'?: boolean
  responses?: Record<string, unknown>
  parameters?: { name: string; in: string }[]
}
type Spec = { paths: Record<string, Record<string, Operation>>; components: { schemas: Record<string, unknown> } }

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
}

function router(): any {
  const container = new Container()
  container.bind<AuthMiddleware>('AuthMiddleware').toConstantValue({
    authenticate: (_req: any, _res: any, next: any) => next(),
  } as any)
  container.bind<AppConfig>('AppConfig').toConstantValue({ aiBackend: 'http://query:8000' } as any)
  return createWeftmemRouter(container)
}

/** authenticate, requireScopes, handler */
function stackOf(path: string): any[] {
  const layer = router().stack.find((l: any) => l.route?.path === path && l.route.methods.get)
  return layer.route.stack.map((l: any) => l.handle)
}

async function call(path: string, req: Record<string, unknown>) {
  const res = { status: sinon.stub().returnsThis(), json: sinon.stub() }
  const next = sinon.spy()
  await stackOf(path)[2]({ headers: { authorization: 'Bearer user-token' }, query: {}, params: {}, ...req }, res, next)
  return { res, next }
}

describe('WeftMem memory routes', () => {
  let fetchStub: sinon.SinonStub

  beforeEach(() => {
    fetchStub = sinon.stub(globalThis, 'fetch')
  })

  afterEach(() => sinon.restore())

  it("relays a read with the caller's own token", async () => {
    const body = { turns: 1, facts: 2, observations: 3 }
    fetchStub.resolves(jsonResponse(200, body))

    const { res, next } = await call('/stats', {})

    const [url, init] = fetchStub.firstCall.args
    expect(url).to.equal('http://query:8000/api/v1/weftmem/stats')
    expect(init.method).to.equal('GET')
    expect(init.headers.authorization ?? init.headers.Authorization).to.equal('Bearer user-token')
    expect(res.json.firstCall.args[0]).to.deep.equal(body)
    expect(next.called).to.equal(false)
  })

  it('keeps a repeated query value, which a single-valued map would collapse', async () => {
    fetchStub.resolves(jsonResponse(200, { items: [] }))

    await call('/memories', { query: { type: ['fact', 'observation'], q: 'turtle', limit: '20', ignored: { a: 1 } } })

    expect(fetchStub.firstCall.args[0]).to.equal(
      'http://query:8000/api/v1/weftmem/memories?type=fact&type=observation&q=turtle&limit=20',
    )
  })

  it('escapes the id in the path so it cannot reach another route', async () => {
    fetchStub.resolves(jsonResponse(200, { item: {} }))

    await call('/memories/:memoryId', { params: { memoryId: '../stats?x=1' } })

    expect(fetchStub.firstCall.args[0]).to.equal('http://query:8000/api/v1/weftmem/memories/..%2Fstats%3Fx%3D1')
  })

  it('passes "memory is off" on as a 404 with the service\'s words, not as an empty answer', async () => {
    fetchStub.resolves(jsonResponse(404, { detail: 'WeftMem is not enabled' }))

    const { res, next } = await call('/stats', {})

    expect(next.calledOnce).to.equal(true)
    const error = next.firstCall.args[0]
    expect(error).to.be.instanceOf(NotFoundError)
    expect(error.message).to.equal('WeftMem is not enabled')
    expect(res.json.called).to.equal(false)
  })

  it('does not turn a service failure into an empty list', async () => {
    fetchStub.resolves(jsonResponse(500, { detail: 'boom' }))

    const { res, next } = await call('/memories', {})

    expect(next.firstCall.args[0]).to.be.instanceOf(Error)
    expect(res.json.called).to.equal(false)
  })

  it('needs conversation:read on an OAuth token, and none for a signed-in session', () => {
    const check = stackOf('/graph')[1]
    const oauth = (oauthScopes: string[]) => ({ user: { isOAuth: true, oauthScopes } })

    const refused = sinon.spy()
    check(oauth(['kb:read', 'code:read']), {}, refused)
    expect(refused.firstCall.args[0]?.message).to.include('conversation:read')

    const allowed = sinon.spy()
    check(oauth(['conversation:read']), {}, allowed)
    expect(allowed.firstCall.args).to.deep.equal([])

    const session = sinon.spy()
    check({ user: { userId: 'u1', orgId: 'o1' } }, {}, session)
    expect(session.firstCall.args).to.deep.equal([])
  })

  it('serves reads only', () => {
    const methods = router()
      .stack.filter((l: any) => l.route)
      .flatMap((l: any) => Object.keys(l.route.methods))
    expect(new Set(methods)).to.deep.equal(new Set(['get']))
  })
})

describe('WeftMem memory routes match the spec', () => {
  const spec = yaml.load(readFileSync(SPEC, 'utf8')) as Spec

  const served = (): string[] =>
    router()
      .stack.filter((l: any) => l.route)
      .flatMap((l: any) =>
        Object.keys(l.route.methods).map((m) => `${m} /weftmem${String(l.route.path).replace(/:(\w+)/g, '{$1}')}`),
      )
      .sort()

  const documented = (): string[] =>
    Object.entries(spec.paths)
      .filter(([path]) => path.startsWith('/weftmem/'))
      .flatMap(([path, operations]) => Object.keys(operations).map((m) => `${m} ${path}`))
      .sort()

  it('documents exactly the routes the gateway serves', () => {
    expect(documented()).to.deep.equal(served())
  })

  it('documents each as a conversation:read operation kept out of the generated SDK', () => {
    for (const [path, operations] of Object.entries(spec.paths).filter(([p]) => p.startsWith('/weftmem/'))) {
      const operation = operations.get
      expect(operation?.operationId, path).to.match(/^(get|list)Weftmem/)
      expect(operation?.['x-pipeshub-sdk'], path).to.equal(false)
      expect(operation?.security, path).to.deep.equal([{ bearerAuth: [] }, { oauth2: ['conversation:read'] }])
      expect(Object.keys(operation?.responses ?? {}), path).to.include.members(['200', '400', '401', '403', '404', '503'])
    }
  })

  it('documents the query parameters the handlers pass on', () => {
    const names = (path: string) => (spec.paths[path]?.get?.parameters ?? []).map((p) => p.name).sort()
    expect(names('/weftmem/memories')).to.deep.equal(
      ['entity', 'limit', 'offset', 'q', 'speaker', 'status', 'type'],
    )
    expect(names('/weftmem/memories/{memoryId}')).to.deep.equal(['memoryId'])
    expect(names('/weftmem/entities')).to.deep.equal(['limit', 'q'])
    expect(names('/weftmem/graph')).to.deep.equal(['limit'])
  })

  it('defines every schema the operations point at', () => {
    const text = JSON.stringify(spec.paths)
    const wanted = new Set([...text.matchAll(/#\/components\/schemas\/(Weftmem\w+)/g)].map((m) => String(m[1])))
    expect(wanted.size).to.be.greaterThan(0)
    for (const name of wanted) expect(spec.components.schemas, name).to.have.property(name)
  })
})
