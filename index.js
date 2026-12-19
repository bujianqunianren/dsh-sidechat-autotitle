import { executeSessionTitleLlm, resolveSessionTitleLlmConfig } from '@deepseek-ai/dsh-session-title-llm'
import {
  analyzeSideConversationEvents,
  buildTitleInput,
  isDefaultSideConversationTitle,
  PROVIDER_ID,
  titleFromModelResponse,
  titleSystemPrompt,
} from './lib/logic.js'

export const name = 'sidechat-autotitle'
export const inject = ['llm', 'sessionTitle', 'sessionQuery', 'sessionController', 'workspaceRegistry']

/** Title requests inherit the side conversation's recorded route and use a small, bounded auxiliary call. */
const EXECUTION = resolveSessionTitleLlmConfig({
  maxInputBytes: 16384,
  maxOutputTokens: 4096,
  timeoutMs: 60_000,
})

function errorMessage(error) {
  return error instanceof Error ? error.message : String(error)
}

/**
 * Register the auto-title behavior and fill in default-titled side
 * conversations that already exist when the plugin loads.
 * @param {import('@deepseek-ai/cordis').Context} ctx - Host context.
 */
export function apply(ctx) {
  const lifetime = new AbortController()
  const started = new Set()

  function warn(message, error) {
    if (lifetime.signal.aborted) return
    ctx.logger?.warn(`${message}: ${errorMessage(error)}`)
  }

  async function generateTitle(session, firstHuman, route) {
    if (lifetime.signal.aborted || started.has(session.id)) return
    if (!isDefaultSideConversationTitle(ctx.sessionTitle.get(session)?.title)) return
    started.add(session.id)
    try {
      const response = await executeSessionTitleLlm(ctx, EXECUTION, {
        session,
        messages: [firstHuman],
        route,
        signal: lifetime.signal,
      }, PROVIDER_ID, {
        system: titleSystemPrompt(),
        input: buildTitleInput(firstHuman, EXECUTION.maxInputBytes),
        messageSeqs: [firstHuman.seq],
        selectReasoningEffort: model => model.reasoning?.efforts[0]?.id,
      })
      const title = titleFromModelResponse(response)
      // A manual rename may have landed while the model request was in flight.
      if (!isDefaultSideConversationTitle(ctx.sessionTitle.get(session)?.title)) return
      ctx.sessionTitle.rename(session, title)
    } catch (error) {
      warn(`sidechat-autotitle: failed to title side conversation "${session.id}"`, error)
    }
  }

  async function handleRequestHeader(session) {
    if (lifetime.signal.aborted || started.has(session.id)) return
    if (ctx.workspaceRegistry.archivedSessionIds.includes(session.id)) return
    if (!isDefaultSideConversationTitle(ctx.sessionTitle.get(session)?.title)) return
    const ownEvents = await session.readEvents(session.inheritedEventCount)
    const analysis = analyzeSideConversationEvents(ownEvents)
    if (analysis.attempted || analysis.firstHuman === undefined || analysis.route === undefined) return
    await generateTitle(session, analysis.firstHuman, analysis.route)
  }

  // Every own model request follows its first own human message. A
  // request/header event therefore proves the route needed for the title call.
  ctx.on('session/event', (session, event) => {
    if (event.type !== 'request/header') return
    if (session.header.origin !== 'side') return
    void handleRequestHeader(session).catch(error => {
      warn(`sidechat-autotitle: failed to prepare a title for side conversation "${session.id}"`, error)
    })
  })

  async function titleExistingSideConversations() {
    const records = await ctx.sessionQuery.listSessions(lifetime.signal)
    const archived = new Set(ctx.workspaceRegistry.archivedSessionIds)
    const candidates = records.filter(record =>
      record.header.origin === 'side'
      && (record.live || record.persisted)
      && !archived.has(record.header.id))
    if (candidates.length === 0) return
    const titles = await ctx.sessionQuery.readTitleSnapshots(
      candidates.map(record => record.header.id),
      lifetime.signal,
    )
    for (const result of titles) {
      if (lifetime.signal.aborted) return
      if (result.status !== 'fulfilled') continue
      const { session: header, title } = result.value
      if (header.origin !== 'side' || archived.has(header.id)) continue
      if (!isDefaultSideConversationTitle(title?.title) || started.has(header.id)) continue
      try {
        const snapshot = await ctx.sessionQuery.readSession(header.id)
        if (snapshot.session.origin !== 'side') continue
        const analysis = analyzeSideConversationEvents(snapshot.events.slice(snapshot.inheritedEventCount))
        if (analysis.attempted || analysis.firstHuman === undefined || analysis.route === undefined) continue
        const resolved = await ctx.sessionController.resolveAgent(header.id)
        if ('error' in resolved) continue
        const session = resolved.agent.session
        if (ctx.workspaceRegistry.archivedSessionIds.includes(header.id)) continue
        if (!isDefaultSideConversationTitle(ctx.sessionTitle.get(session)?.title)) continue
        await generateTitle(session, analysis.firstHuman, analysis.route)
      } catch (error) {
        warn(`sidechat-autotitle: failed to backfill side conversation "${header.id}"`, error)
      }
    }
  }

  ctx.effect(() => () => {
    lifetime.abort(new Error('sidechat-autotitle plugin unloaded'))
  }, 'sidechat-autotitle: abort in-flight title requests')

  void titleExistingSideConversations().catch(error => {
    warn('sidechat-autotitle: failed to list side conversations for title backfill', error)
  })
}
