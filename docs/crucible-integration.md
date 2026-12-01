# Crucible Integration Design

**Status:** Draft proposal  
**Scope:** Optional local 3D scene creation and rendering for local LLM conversations  
**Implementation owner:** TBD

## 1. Summary

Add an optional Crucible-backed 3D capability to `llm-search`. A local model can create and revise bounded 3D scenes through an automatically injected `create_3d_scene` tool, without the user configuring an MCP client or writing scene code. The built-in chat UI can display the resulting interactive scene and link to it locally.

Keep the current Python/FastAPI middleware and search stack unchanged when 3D is disabled. Run Crucible in a separate, optional Node.js service. The middleware communicates with that service through a small private HTTP API; it does not embed JavaScript execution or render scenes inside Python.

This proposal uses Crucible's bounded JSON scene-authoring API as the model-facing contract. It does **not** make a decision to reimplement Crucible's MCP server or to expose arbitrary MCP tools through llm-search. Crucible's MCP server is a separate stdio interface; its existing tool calls should not be assumed to be HTTP endpoints.

## 2. Goals

- Let a user with a local LLM request a 3D scene in ordinary chat, with no MCP client configuration.
- Return a stable local viewer URL that the built-in chat UI can show in an iframe or dedicated scene panel.
- Let the model create a scene and make bounded edits to that scene in follow-up turns.
- Keep scene inputs declarative JSON; never execute model-generated JavaScript or shell commands.
- Keep Crucible optional so users who only need search do not need Node.js, a browser renderer, or additional containers.
- Keep the service boundary small enough that Crucible can be upgraded independently.

## 3. Non-goals for the first version

- Replacing or changing `web_search` and `fetch_page`.
- Requiring users to install or configure an MCP client.
- General-purpose code execution, arbitrary shaders, arbitrary URLs, or arbitrary filesystem access.
- Full support for every Crucible feature, addon, import format, render job, or MCP tool.
- Returning large image or geometry payloads through the LLM conversation.
- Making generated scenes public or remotely hosted.

## 4. Current system and integration point

`llm-search` already injects built-in tools through `tool_registry.py`, dispatches built-in tool calls server-side through `TOOL_EXECUTORS`, and runs the tool-call loop in `tool_loop.py`. The chat UI talks to the middleware through its existing proxy. That provides a natural path:

```text
User
  │ prompt
  ▼
Chat UI ── existing chat API ──► llm-search (Python/FastAPI)
                                      │
                                      ├── existing web_search/fetch_page ──► SearXNG / web
                                      │
                                      └── create_3d_scene ── private HTTP ──► Crucible service (Node.js)
                                                                                  │
                                                                                  └── browser loads local Crucible viewer
```

The local model sees a small function-tool schema. The Python middleware validates and dispatches the call. The Crucible service validates the scene recipe and owns scene state/rendering. The chat UI receives a scene identifier and same-origin viewer URL, then presents the result.

## 5. Proposed architecture

### 5.1 Python middleware

- Add an optional `create_3d_scene` built-in tool and executor.
- The tool accepts either a new scene recipe or an edit request targeting a scene ID. The exact schema should be intentionally small; see the MVP proposal below.
- The executor calls the configured Crucible service using an async HTTP client, with explicit connect/read timeouts and response-size limits.
- Return compact text/JSON to the model: success or actionable error, scene ID, revision, and viewer URL. Do not include scene binaries or full-resolution render output in the tool result.
- Keep this tool out of the model's available tool list when the feature is disabled or the Crucible service is unavailable at startup/configuration time.
- Tool errors should be returned to the model as bounded, useful feedback; service exceptions must not crash the chat request.

### 5.2 Crucible service (Node.js sidecar)

- Run as a separate optional Docker Compose service, or separately on the host for native development.
- Require a supported Node.js version for the selected Crucible release (Crucible currently documents Node.js 20.19 or later for its package/runtime; verify the pinned release during implementation).
- Provide a narrow HTTP adapter over Crucible's JSON scene-authoring/rendering APIs. The adapter owns scene IDs, revisions, limits, and viewer routes.
- Serve a local browser viewer that loads the scene through the Crucible package and renders using the user's browser WebGL2 support. WebGPU can be an enhancement, not an MVP prerequisite.
- Bind the service to the internal Docker network by default. The chat UI should reach it through the existing chat-client proxy or another same-origin route, so the browser does not need direct access to an untrusted container hostname.
- Do not expose Crucible's stdio MCP transport as HTTP by assumption. If the implementation chooses to wrap the MCP server instead of using the scene API directly, that is a different adapter choice and needs a documented decision, lifecycle design, and security review.

### 5.3 Chat UI

- Render a scene card from a recognized tool result: title/summary, loading/error state, and an interactive preview or open-in-new-tab link.
- Prefer a same-origin URL proxied by the chat-client service to the Crucible viewer, avoiding browser mixed-origin and Docker DNS issues.
- Use a sandboxed iframe with a restrictive policy appropriate to the viewer. Do not allow arbitrary navigation or scripts from model-provided URLs.
- Keep ordinary text-only chat working if the browser lacks WebGL2 or the Crucible service is disabled.

## 6. Model-facing tool and scene lifecycle

### 6.1 Proposed MVP interaction

Keep the model's contract simple and based on structured data rather than generated code. A possible first tool schema is:

```json
{
  "type": "function",
  "function": {
    "name": "create_3d_scene",
    "description": "Create a bounded interactive 3D scene or revise a scene you created earlier.",
    "parameters": {
      "type": "object",
      "properties": {
        "prompt": { "type": "string", "description": "What the scene should depict or how it should change." },
        "scene_id": { "type": "string", "description": "Existing scene ID for a revision; omit to create a scene." }
      },
      "required": ["prompt"]
    }
  }
}
```

This prompt-based draft leaves a key design choice open: either have the model return a bounded Crucible recipe/operation payload as tool arguments, or have the service turn a short scene prompt into a recipe. The latter would require a second model call or a deterministic template layer, so it should not be implied without a concrete implementation. Prefer a structured recipe/operation payload for the first implementation if the target local models can reliably produce it. Validate it against Crucible's supported schema and configured limits.

Do not ship the example schema unchanged without resolving that choice. Tool arguments should represent data the middleware can validate and forward, not an instruction that silently assumes the service can generate scenes from natural language.

### 6.2 Scene lifecycle

1. The model requests scene creation; middleware validates the tool arguments.
2. The Crucible service validates the JSON recipe, creates the scene, assigns a server-generated opaque ID, and returns its current revision.
3. The tool result provides the scene ID and a local viewer URL. The chat UI displays the scene.
4. On a later edit, the model supplies the existing scene ID and bounded operations, including the expected revision where supported.
5. The service applies edits atomically. Stale revisions or invalid operations fail without publishing partial state.
6. Scenes have an explicit lifetime and resource limits. Expired or disposed scenes release renderer and memory resources.

Crucible's optional `agent-scene` API is a promising foundation: it accepts bounded JSON recipes and typed edits, validates inputs, supports revisions/checkpoints, and does not execute JavaScript. Confirm the package export, browser/runtime ownership, and current release API before selecting it as the concrete backend. Its documented scene-authoring addon does not itself provide an MCP transport or allocate GPU resources; the integration must provide the viewer/renderer lifecycle.

## 7. Service API sketch

The following is a design sketch, not a committed API contract. Keep HTTP endpoints private to the Compose network and version them if they become a supported boundary.

- `GET /health` — service readiness and Crucible version; no scene data.
- `POST /v1/scenes` — validate and create a scene from a bounded recipe; return `{ scene_id, revision, viewer_path }`.
- `PATCH /v1/scenes/{scene_id}` — apply a bounded operation batch with `expected_revision`; return the new revision and viewer path.
- `GET /v1/scenes/{scene_id}` — return compact scene metadata and revision, not the full recipe unless explicitly needed.
- `DELETE /v1/scenes/{scene_id}` — dispose a scene and release resources.
- `GET /viewer/{opaque_token}` — serve the viewer shell for an authorized scene; the viewer fetches scene state from the service.

Authentication between containers may be unnecessary on a private isolated Compose network for a single-user local deployment, but the service must still validate origin/host and avoid binding publicly by default. If LAN access is supported, add an explicit threat model and access control rather than assuming the Docker network is a security boundary.

## 8. Configuration and deployment

Add feature settings along these lines (names are provisional):

```dotenv
ENABLE_3D=false
CRUCIBLE_SERVICE_URL=http://crucible:3000
CRUCIBLE_TIMEOUT_SECONDS=60
CRUCIBLE_MAX_SCENES=4
CRUCIBLE_SCENE_TTL_SECONDS=3600
```

- Default `ENABLE_3D` to false for backward-compatible installs.
- Add a `crucible` Compose service behind an optional profile or equivalent opt-in. Avoid starting it for normal `docker compose up` unless the product explicitly chooses otherwise.
- Keep the Crucible service's browser viewer port internal; expose only the existing chat and middleware ports to the host by default.
- Document required browser capabilities and the extra CPU/RAM/GPU use.
- Pin Crucible to a tested package version rather than `latest`; its pre-1.0 minor releases may change APIs.
- Provide a native-development path that runs the Node service separately while Python runs via `llm-search`/pip.
- If the service is unreachable, health reporting should identify 3D as unavailable while keeping search/chat operational.

## 9. Security, privacy, and resource limits

- Treat all model-provided scene data as untrusted input. Validate as plain JSON with finite numbers, bounded nesting and payload size, supported enum values, and no unknown fields where the Crucible contract requires that.
- Never evaluate model-generated JavaScript, HTML, shell commands, shader source, or filesystem paths.
- Do not fetch arbitrary remote assets/URLs. If asset support is later added, use an explicit local catalog and size/type limits.
- Use server-generated scene IDs and viewer tokens; do not let callers select filesystem paths or arbitrary output filenames.
- Enforce per-scene and global caps for nodes, geometry, vertices/bytes, operations, image dimensions, open scenes, concurrent renders, and render duration. Reuse Crucible's own limits where available and apply a stricter deployment-level budget if needed.
- Add TTL/cleanup for abandoned scenes, explicit disposal, and cancellation on service shutdown.
- Limit API request/response sizes and avoid logging full recipes, uploaded asset data, or sensitive prompts by default.
- Keep generated content local. The browser loads the local service; no scene is uploaded to Crucible's hosted site unless a future, explicit export feature is implemented.
- Restrict iframe capabilities and use a same-origin proxy. Do not use `allow-same-origin`/`allow-scripts` together casually; verify the browser isolation requirements for Crucible's viewer.
- Consider denial-of-service risks from expensive geometry or rendering. Rate-limit scene creation/edits and serialize or queue GPU-heavy work if required.

## 10. Failure behavior and observability

- Disabled: do not advertise the 3D tool; existing requests behave exactly as before.
- Service unavailable/timeout: return an actionable tool error and let the model continue or explain that 3D is unavailable; do not fail the whole chat request.
- Invalid recipe or operation: return a concise validation error and preserve the last committed revision.
- Stale revision: report the current revision and ask the model to inspect/retry; never apply stale edits silently.
- Browser without WebGL2: show an unsupported-rendering message and retain any available scene metadata.
- Render failure after a successful scene edit: distinguish the committed scene revision from preview failure; do not claim the edit was rolled back if it was committed.
- Add health status, service version, active scene count, render duration/failure counters, and cleanup events. Avoid exposing recipe contents through public stats endpoints.

## 11. Implementation phases

1. **Spike:** Verify the pinned Crucible package's `agent-scene` recipe API, renderer lifecycle, browser build, and whether it can be served in the existing UI deployment model without MCP. Produce one scene from a static fixture.
2. **Service boundary:** Build a minimal Node sidecar with health, create, inspect, dispose, and viewer routes. Add validation/resource budgets and tests.
3. **Tool loop:** Add feature configuration, conditional tool injection, Python HTTP executor, timeout/error handling, and non-streaming tests. Ensure the streaming loop uses the same executor/registry semantics.
4. **UI:** Add a same-origin viewer route/proxy and scene card/iframe, including loading, unavailable, and rendering-error states.
5. **Compose and docs:** Add the opt-in deployment profile, pin the Crucible version, update `.env.example` and README setup, and document hardware/browser requirements.
6. **Hardening:** Test limits, cleanup, concurrency, unauthorized scene access, malformed payloads, missing GPU/WebGL2, service restart, and stale revisions. Only then consider asset imports, image capture in chat, richer edits, MCP compatibility, or offline render jobs.

## 12. Acceptance criteria for the MVP

- Existing search-only Compose and pip workflows do not require Node.js or Crucible and continue to pass.
- With 3D explicitly enabled, a compatible local model can create a basic scene and the chat UI displays an interactive local preview without user MCP configuration.
- The model cannot cause arbitrary code execution or arbitrary remote/file access through the feature.
- Invalid and over-budget scene inputs are rejected with bounded, actionable errors.
- Scene edits are revision-checked and atomic; failed edits preserve the last valid scene.
- Service failure, timeout, or unsupported browser rendering does not take down normal chat/search.
- Abandoned scenes are cleaned up according to the configured lifecycle policy.

## 13. Open decisions

1. **Scene authoring contract:** Should the LLM provide Crucible-native recipe/operation JSON directly, or should a separate prompt-to-recipe component produce it? The first is simpler and avoids implying unimplemented generative behavior; the second may be easier for weak tool-calling models but adds model orchestration and complexity.
2. **Crucible API choice:** Use the `agent-scene` package directly in a custom Node service, or privately drive Crucible's MCP server with an internal MCP client? The latter avoids asking users to configure MCP but still introduces MCP internally and needs a persistent stdio process/session design. Verify APIs and capabilities before deciding.
3. **Renderer location:** Render in the user's browser via a viewer page, or use Crucible's headless browser/runtime for server-side PNGs? Browser rendering makes interactive scenes natural but requires UI integration; server-side capture adds browser/GPU lifecycle and resource pressure.
4. **Viewer serving/proxy:** Have the chat-client proxy viewer assets and APIs, or serve a dedicated local viewer origin? Prefer same-origin proxying for the initial local-only design, subject to browser isolation requirements.
5. **Scene persistence:** In-memory with TTL for MVP, or durable recipes on a volume? In-memory is simpler and safer for a first pass but loses scenes on restart.
6. **Availability/default:** Keep disabled by default, or make it a separately opt-in Compose profile? Recommendation: disabled by default and opt-in.
7. **Supported feature subset:** Which geometry, materials, lighting, motion, and export features should the first schema expose? Start with a small subset and use Crucible capability reporting to avoid hand-maintaining a broad unsupported schema.

## 14. References

- llm-search tool registry: `src/llm_search/tool_registry.py`
- llm-search tool loop: `src/llm_search/tool_loop.py`
- llm-search Compose stack: `docker-compose.yml`
- Crucible repository: https://github.com/codepawl/crucible
- Crucible scene-authoring contract: https://github.com/codepawl/crucible/blob/main/docs/agent-scene.md
- Crucible MCP documentation (describes its stdio transport and distinction from the scene API): https://github.com/codepawl/crucible/blob/main/docs/mcp.md
