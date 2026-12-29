# GenkiX dashboard

Local research demonstration. The replay uses synthetic minute readings and
committed aggregate reports from Phases 8, 9, 10, 11 and 13. My check-in
accepts separate self-reports.
No participant files, model fitting, remote services or GPU installation are required.

**Research only.** The [final holdout comparison](../reports/phase16_3_3_holdout.md)
failed the predictive acceptance rule. The cohort is permanently consumed.
Inference must abstain. Fatigue analysis shows the final result separately
from the development tables. The JSON download covers development aggregates.
My check-in and the wellness rules use self-reports independently of these models.

## Run the production build

From the repository root in PowerShell, use the existing Python 3.13 environment
and Node 22.17 or a compatible Node 22 release. For a fresh checkout first follow
the root Python setup. The backend lock covers the dashboard additions and test
client in the existing environment. The root scientific dependencies remain
separately managed.

```powershell
.venv\Scripts\python.exe -m pip install -r app/backend/requirements.lock
Push-Location app/frontend
npm.cmd ci
npm.cmd run build
Pop-Location
.venv\Scripts\python.exe -B -m uvicorn --app-dir src app.backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 2048 --no-access-log
```

Open [GenkiX locally](http://127.0.0.1:8000). Build before starting the API
so it can mount the frontend bundle. Keep the demo bound to loopback. It has
no authentication or public deployment configuration. Stop with Ctrl+C.

For live frontend edits, leave the API running and use a second terminal
in `app/frontend`. Run `npm.cmd run dev` and open
[the Vite preview](http://127.0.0.1:5173). Vite proxies local API and WebSocket
requests. Restart the Python server after backend edits.

## Controls and interpretation

- Press play, step a minute, change speed or scrub through 08:00–11:59.
  Playback starts paused at 08:59 with one hour visible. At 1× one second
  advances one simulated minute. Seeking replaces the trailing window.
- Select a sensor on the body, then its readout to inspect the chart.
  Hotspots are illustrative navigation anchors, not validated device placements.
  Drag to rotate, wheel or pinch to zoom, right-drag or use two fingers to pan.
  Use the model controls for auto-rotation, reset, 2D view and fullscreen.
- The 3D scene loads on demand with a 30 FPS target and capped pixel ratio.
  Display settings control effects. Reduced-motion preferences disable default
  animations. WebGL2 failure falls back to the SVG map.
- Edit layout on wide workspaces (1010 px or more). Drag the handles or resize
  from the lower right corner. Reset layout in Display settings. Compact screens use a
  fixed touch layout. Layout storage contains only widget IDs and geometry.
- The wellness tab runs hypothetical cases only. Do not enter identifying or
  personal information. Rules preserve source links, limitations and abstentions.
- Synthetic motion and sensor readings demonstrate timing and interaction.
  They have no validated physiological relationship. The dashboard never
  predicts a fatigue score. The only replay assessment marker is at the last simulated
  minute, when inference abstains. No continuous or live forecast is supported.
  Aggregate performance, uncertainty and explanations describe development data.

## My check-in

Open **My check-in** in the sidebar. Answer all four questions using the
[original scales](../docs/DATA_DICTIONARY.md). Q1 is the reported fatigue
score from 1 to 10. Q2 records perceived change since yesterday. Q3 and Q4
record physical and mental exhaustion frequency. Check screen work only
when relevant. Unchecked means unspecified. Select **Record check-in**.

Only Q1 and the optional screen-work response enter the Phase 12 rules.
The result shows the submitted Q1, optional actions, rationale, limitations
and sources, or an explicit abstention. The rules do not use a past entry,
replay data or a model output. The history shows each accepted check-in
with its local submission time, including multiple entries on the same day.
Charts show the most recent 30 responses by order, without filling gaps or
assigning fatigue categories. Frequency labels preserve their original order.

### History and privacy

- History survives navigation within this page. By default it lives in
  memory and clears on reload or close. The local API validates one submission
  at a time. It retains no history and provides no history lookup.
- **Save history on this device** opts the browser profile into storing
  all current and future answers, screen-work context and timestamps under
  `genkix.assessments.v1`. Storage is unencrypted, shared across tabs at
  the same origin and separate from the layout. Use a private profile.
  Changing host or port changes which saved copy is accessible.
- Turn saving off to remove the saved copy and keep the open session.
  The trash icon deletes one entry. **Delete all history** requires
  confirmation and also disables saving. If the browser blocks deletion,
  the open session clears but a saved copy may remain. Retry deletion or
  clear site data in the browser before reloading.
- The Wellness tab remains a fictional scenario tool. Only synthetic fixtures
  are used for screenshots and reports. No responses go to an external
  service. Following a source link opens the publisher's site.

## Motion controls

Display settings → Animated effects controls motion for this session.
System reduced motion overrides the switch, including changes while the page
is open. Enable Auto rotate separately. Dragging, panning, zooming or
resetting the camera stops automatic rotation.

The [platform, scan, particles and flowing connections](../reports/figures/phase14_1-motion.png)
are decorative. They can move while replay is paused. They convey no
physiological state, sensor relationship or signal quality. The charts fade
on replay updates and counters show the exact received values throughout.
Scrolling the map out of view or hiding the tab suspends its render loop.
This leaves playback under the user's control. The [mobile layout](../reports/figures/phase14_1-mobile.png)
retains the same controls.

## Interfaces

- `GET /api/summary` projects reviewed aggregates into typed response models.
  No path parameter or participant lookup is supported.
- `POST /api/assessments` accepts a JSON object with integer `q1` (1–10),
  `q2` (Better, Same, Worse), `q3` and `q4` (Never, Sometimes, Regularly,
  Often, Always), and optional boolean or null `screen_work`. Unknown keys
  and invalid values yield HTTP 422 without echoing the input. The response
  identifies `self_report`, returns a null prediction and includes the
  existing recommendation decisions. Success and validation responses use
  `Cache-Control: no-store`. Do not pass answers in URLs.
- `POST /api/wellness` accepts a synthetic Q1 integer from 1 to 10 or null,
  and an optional boolean `screen_work`. Extra fields are rejected.
- `WS /api/replay` accepts one JSON cursor such as `{"minute":59}` and responds
  with at most 60 frames up to that minute. Commands outside 0–239 return an
  error. The client allows one outstanding request and pauses on disconnect.
  Replay uses a bounded synthetic tape shared by local clients. Session cursors
  remain independent. No server-side participant state is exposed.
- The UI consumes these contracts independently of the core Python modules.
  Future models or retrieval adapters must retain the same safety gates and
  aggregate-only public boundaries.

## Checks

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_dashboard.py
.venv\Scripts\python.exe -B scripts/validate_assessments.py
.venv\Scripts\python.exe -B -m unittest discover -s tests
Push-Location app/frontend
npm.cmd test
npm.cmd run build
node smoke.mjs
node assessments.mjs
Pop-Location
```

The browser checks need a running production server and installed Microsoft
Edge. They use Playwright Core without downloading another browser, exercise
WebGL controls and fallback, and write desktop/mobile screenshots to the
OS temporary directory. See [asset licenses](ASSETS.md).

The [assessment checks](../reports/phase15_assessment_report.md) publish
aggregate counts only. The browser test uses an isolated context, labels
synthetic screenshots and tests navigation, persistence, deletion and errors.

## Visual review

The [desktop capture](../reports/figures/phase14-desktop.png) uses the
reference viewport of 1672 × 941. The three columns, dark background, teal
controls, holographic mesh and pulsing markers follow the design. The
[mobile layout](../reports/figures/phase14-mobile.png) stacks the panels
with playback directly below the map. The [SVG capture](../reports/figures/phase14-svg.png)
uses reduced motion and forced WebGL2 failure.

The demo retains synthetic labels, a surface mesh without anatomical layers,
step counts and aggregate forecast errors. The reference's participant ID,
live status, projected trajectory and timed advice would misrepresent the demo.
The gauge stays empty, including at the last replay marker.

The production build separates Recharts for independent caching. Phase 14.1
uses a 340 kB minified entry bundle and 453 kB of charts on the overview.
The lazy 3D bundle is about 975 kB and triggers Vite's
500 kB warning. The overview requests it when the WebGL map mounts.

One local headless Edge run at 1440 × 900 measured 30.1 WebGL frames/s
over six seconds of playback with auto-rotation. The test counts animation frames
with indexed canvas draws. Sampled Windows working sets were 844 MiB for Edge
processes and 77 MiB for the API including its launcher. Samples were taken separately,
can include shared memory and do not measure peak usage or GPU memory.
Other browsers and devices may differ.
