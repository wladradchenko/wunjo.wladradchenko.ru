# Plugin format (`.wmplugin`)

A Wunjo Make plugin is a small Python program plus a manifest that tells the
editor **what it operates on**, **how to run it**, and **what it needs**. Plugins
live outside the free application and are loaded by the user (from a folder or a
`.wmplugin` archive) or, later, written by the built-in assistant.

This directory holds the reference plugins and the packer. Treat `plugin.json`
here as the source of truth for the format is the desktop software validates against
exactly these fields.

## Directory layout

```
<plugin-id>/
  plugin.json          # manifest (required, see below)
  main.py              # entry point (required)
  requirements.txt     # pip deps, one per line (optional; empty ⇒ no venv)
  effects/             # optional effect XMLs the plugin adds to the editor
  guidance/            # optional skills/ and loops/ for the assistant
  assets/              # optional bundled files
  models/              # created on the user machine; NEVER shipped in the archive
```

Packaged, that becomes `<plugin-id>-<version>.wmplugin` is a plain ZIP with the
same tree at its root. Model weights are **not** packed; they are downloaded on
install from the `models` URLs (keeps archives small and licensing clean).

## File `plugin.json`

| Field | Type | Required | Meaning |
|---|---|---|---|
| `manifest_version` | int | yes | Format version. Currently `1`. |
| `id` | string | yes | `^[a-z0-9][a-z0-9-]{1,63}$`. Must equal the folder name. |
| `name` | string | yes | Human title shown in menus and the importer. |
| `version` | string | yes | Semver, e.g. `1.0.0`. |
| `author` | string | no | Displayed in the importer and on the plugin's About window. |
| `author_email` | string | no | Puts a "write to the author" button on that window. |
| `description` | string | no | One or two sentences. |
| `license` | string | no | SPDX id or free text (e.g. `GPL-3.0-only`, `Proprietary`). Shown before import. |
| `homepage` | string | no | URL shown in the importer. |
| `kind` | enum | yes | `api` (calls a paid HTTP provider) or `local` (runs models on this machine). Drives key handling; the environment is chosen by `venv` below. |
| `venv` | enum | no | `private` (**default**) ⇒ the plugin gets its own environment `venv-<id>`, isolated from everything else. `shared` ⇒ it reuses the global `venv`. Keep the default; pick `shared` only for light, conflict-free deps you have vetted — populating the global venv is a rare, manual act, not something a downloaded plugin should assume. |
| `target` | enum | yes | `video`, `audio`, `face`, `generator`, `prompt`, or `agent` — decides where the plugin appears (see below). |
| `entry` | string | yes | Entry script relative to the plugin root. |
| `library` | string | no | A JSON file describing the user's own files in the plugin's cloud, listed on the *Online Resources* tab (see *Files in the cloud*, since 3.1). |
| `python` | string | no | Minimum interpreter, e.g. `python3.10`. Informational for now. |
| `requirements` | string | no | Path to a pip requirements file. Empty/absent ⇒ no environment is built and the plugin runs on the system Python (regardless of `venv`). |
| `provider` | object | if `kind=api` | `{ "name", "key_setting", "signup_url" }`. `name` keys the stored API key; the key reaches the plugin only as env `WUNJO_KEY_<NAME>` (upper-cased), never on the command line, never in the model context. |
| `models` | array | no | `[{ "name", "url", "sha256", "size_mb", "auto_download" }]`. Downloaded into `models/` on install. A weight may also declare `unpack` (`zip` or `tar.gz` — the download is an archive, extracted into `models/<name>/` with the executable bit restored) and, when it comes in variants, which machine it is for: `platform` (`linux-x64`, `windows-x64`, `macos-arm64`), `backend` (`cuda`, `vulkan`, `cpu`) and `min_vram_gb` / `max_vram_gb`. Only the variants this machine can run are listed and downloaded, so one entry per name may appear several times. `optional: true` marks a weight only one feature needs: install does not fetch it and running does not wait for it — the plugin asks with `need:` when that feature is used. Optional weights of a size (`variant`) come with the size in *Manage models*; the rest are offered per `group`, as one download, under *Optional models* (since 3.1). |
| `variants` | array | no | The sizes the model comes in, smallest first, for the user to pick one (see *Model variants*). |
| `hardware` | object | no | `{ "min_vram_gb", "cpu_ok" }`. Used later by the feasibility check. |
| `os` | array | no | Subset of `["linux","windows","macos"]`. Import is refused on an unsupported OS. |
| `min_app_version` | string | no | Oldest Wunjo Make this plugin works with, e.g. `"3.1"` (see *Application version range*). |
| `max_app_version` | string | no | Newest Wunjo Make this plugin works with. |
| `params` | array | no | UI form spec (see *Parameters*). |
| `effects` | array | no | Paths of effect XMLs the plugin adds to the effect list (see *Effects*). |
| `guidance` | object | no | `{ "skills": [...], "loops": [...] }`: markdown the plugin adds to the assistant's library (see *Skills and loops for the assistant*). |
| `input` | object | yes | What the plugin consumes (see *Targets*). |
| `result` | object | yes | `{ "type": video\|audio\|image\|subtitle\|none, "place": bin\|timeline\|replace-zone\|none }`. |

### Model variants

A model that comes in several sizes is one plugin, not three: declare the
sizes and say which weight belongs to which.

```json
"variants": [
  {"id": "small", "label": "Small — fastest", "min_vram_gb": 0, "cpu_ok": true},
  {"id": "large", "label": "Large — best", "min_vram_gb": 6, "cpu_ok": false,
   "note": "non-commercial use only (CC-BY-NC-4.0)"}
],
"models": [
  {"name": "small/model.safetensors", "variant": "small", "url": "…", "size_mb": 95},
  {"name": "large/model.safetensors", "variant": "large", "url": "…", "size_mb": 1280},
  {"name": "shared.onnx", "url": "…", "size_mb": 3}
]
```

The plugin's settings tab then gets the row the speech page has — `Model:`
with the installed sizes to pick from, and a *Manage models* button. The
window behind it lists every size, marks the installed ones, shows the
download size of the selected one and greys out the sizes this machine
cannot run (`min_vram_gb` above the card's memory, or `cpu_ok: false` with
no card at all) with the reason; `note` becomes the row's tooltip. A size is
installed as a whole — all of its weights — and removed the same way. Until
one is installed the tab recommends the largest that fits. A weight without
`variant` is needed whichever size is chosen and keeps its own row. The
choice reaches the plugin as `job.json → params.variant` and as the
environment variable `WUNJO_MODEL_VARIANT`.

### Targets

| `target` | Appears in | `input.clip` | Notes |
|---|---|---|---|
| `video` | Right-click a timeline clip → **Plugins** submenu | `video` | Set `input.multiple: true` to run over every selected video clip at once. |
| `audio` | Same submenu, but only on clips that carry sound | `audio` | |
| `face` | The little menu that pops from a **detected-face box** in the monitor | `video` | Receives the face rectangle + frame position in the job (see below). |
| `generator` | Right-click on the timeline (an empty spot or a clip) → **Plugins**, which opens the plugin's card in the **Chat** | `none` | Creates media from nothing (text→audio/image/video). Needs a `generate` block (see *Generators*). |
| `prompt` | Right-click the timeline or a clip → **Plugins** | `none` | Opens an editable draft in the current chat. Requires `prompts`. |
| `agent` | The **Chat** panel, as a way of talking | `none` | Drives the whole editor instead of processing a clip. Cannot be combined with another target. |

### Assistant plugins (`target: agent`)

An assistant plugin is what answers in the Chat panel is the "MCP control" mark.
It is handed one message at a time through `input.action`:

```json
{ "input": { "action": "chat", "message": "cut this on the beats", "session": "…" } }
{ "input": { "action": "stop" } }
```

`stop` arrives when the user switches to another assistant: let go of whatever
is holding memory. It also gets three variables in its environment:
`WUNJO_MCP_DIR` (the MCP server that speaks to the running editor is the same one
an outside agent uses), `WUNJO_MODELS_DIR` (where its weights were downloaded —
a plugin that ships with the app runs from a read-only place and cannot assume
they sit beside it) and `WUNJO_GPU_BACKEND` (`cuda`, `vulkan` or `cpu`).

The reply does **not** come back through `result:`. An assistant writes into the
chat the way any agent does, over the editor's own tools — `chat_assistant`,
`chat_thinking`, `chat_tool_start/progress/end`, so the panel cannot tell an
assistant running here from Claude Code running in a terminal. `result:` only
says the turn is over.

Two rules the editor enforces rather than trusting: an assistant plugin is never
offered to a model through `list_plugins`/`run_plugin` (it would call itself),
and it never appears in a clip menu.

### Optional examples for chat actions

A plugin can supply a local example for a generator ID or a full effect ID in
the top-level `previews` object of `plugin.json`. For a direct script or a group
of effects applied together, use the plugin ID.

```json
"previews": {
  "animation": {"image": "examples/poster.jpg", "video": "examples/clip.webm",
                "inputs": ["examples/source.jpg"]},
  "sample-plugin.edit": {
    "image": "examples/new.jpg", "before": "examples/old.jpg", "comparison": "examples/pair.webm",
    "more": [{"image": "examples/other.jpg", "video": "examples/other.webm"}]
  },
  "illustration": {"image": "examples/sample.jpg"},
  "sample-plugin.restore": {"before": "examples/original.jpg", "image": "examples/result.jpg"},
  "voiceover": {"audio": "examples/voice.wav"}
}
```

Use relative paths within the plugin. Each JPG, PNG, WebP, WebM, MP4 or WAV may be up
to 4 MiB. The first illustrated image can be compared by dragging the divider.
Supply a poster image with video. Clips loop silently on hover or keyboard focus.

For a draggable video comparison, pack each frame as two equal 16:9 views
side by side (input left, output right). The `before` and `image` posters
show the same moment when playback is idle. Use `inputs` for up to four
source stills and `more` for up to five additional visual examples.
Audio plays on request. Without a preview the card shows the plugin icon,
action title, plugin name and execution type from `kind` (local or API).
Opening the chat does not request a quote or send media to the plugin.

### Optional browser sign-in for API providers

Set `provider.device_page` to the HTTPS verification page without a query
or fragment. The editor sets `WUNJO_ACCOUNT_ACTION` in the child process.
Only `connect` allows the plugin to begin a browser sign-in during an explicit
user request. Use `silent` for ordinary jobs and background history reads.
Settings can also send `input.action` equal to `connect` or `disconnect`.
Check for the corresponding environment value before changing an account.

The plugin obtains a verification URL and a display code. It sends one line
to the editor, as in this example.

```text
device:{"url":"https://example.org/connect?code=public-reference","code":"001234","seconds":900}
```

Make checks the declared page, opens the browser and shows a countdown.
Cancellation stops the process. The plugin polls its own service, stores
the key in the system credential manager and emits `device:connected`.
It can then finish the requested quote. Use `device:disconnected` when
an expired credential is removed. Keep secrets out of these messages,
job files, logs and command arguments. Retain manual keys for custom servers.

For a plugin-managed library set `api.pluginHistory` to `true` in the library
descriptor. The editor sends `input.action = "history"` with the resolved
pagination and date parameters in `input.filters`. Return the usual service
response object in `result.history` with `ok: true`. The editor uses the same
response mapping as for its own GET request.

A successful price answer can include a localized `confirm_label` and a
non-secret opaque `quote_id`. Make passes the reference back alongside
`confirmed.price`. Recheck the account, parameters and price before spending.
Older hosts can omit the environment flag and the quote reference.

### Chat prompts (`target: prompt`)

Use a Wunjo build that supports the prompt target. Add these fields to a
regular plugin manifest, keeping the Python entry point for agent calls.

```json
{
  "target": "prompt",
  "prompts": [
    {
      "id": "create",
      "title": "Create a scene",
      "title[ru]": "Создать сцену",
      "hint": "Describe the action and duration.",
      "hint[ru]": "Опишите действие и длительность.",
      "text": "Use My Plugin to create a scene.",
      "text[ru]": "Создай сцену с помощью My Plugin."
    }
  ]
}
```

Each command requires a unique lowercase `id` (letters, digits and dashes),
a `title` and plain `text`. An optional `hint` appears above the input until
the user adds text. It is never sent to the assistant. Localized fields are optional. A single command
appears under the plugin name. Multiple commands form a submenu.
Selecting a command focuses the chat and prepends its visible text to the
draft. Another selection replaces an intact starter and preserves user edits.
Only sending the message asks the active assistant to act. Include the plugin
name in the starter and document its `run_plugin` parameters in the plugin skills.

### Local 3D scenes

A local plugin can add editable project files to the **3D** tab of the Project
Bin. Wunjo displays a binary glTF preview and keeps a reference to the original
project. Source applications, their Python scripts and render settings belong
to the plugin. No application-specific file reader is needed in the editor.

```json
"scene3d": {"extensions": ["example"], "import": true, "open": true}
```

Use lowercase suffixes without a dot. Wunjo reserves GLB for direct viewing.
Set `import` to false to handle only projects the plugin creates. This lets a
specialized plugin coexist with a general importer for the same format.
`open` is optional and enables launching the source application.

A job can include a descriptor alongside its normal media outputs.

```json
{
    "outputs": [],
    "place": "none",
    "scene3d": {
        "source": "shot.example",
        "name": "Take 2",
        "preview": "shot.glb",
        "frames": 96,
        "fps": 24,
        "aspect": 1.77777778
    }
}
```

Only `source` is required to register a project. Set `activate` to true to
open the 3D workspace when the scene is ready. Its default is true for jobs
without media outputs. Set `preview_error` if exporting the preview failed
so the user can still access the source and retry the export manually. Relative paths are resolved
against the job's output directory. Wunjo remembers the plugin that provided
the file. Keep the source and its dependencies available. An already saved
preview can still be viewed if the plugin is uninstalled.

The workspace sends the following operations in `input.action` with the
absolute source path in `input.source`.

- `scene_preview` returns the descriptor above with a new self-contained GLB.
  Include the active camera and sample simultaneous motion as one animation.
  An optional `verticalFov` array holds the perspective camera's vertical
  field of view in degrees, one value per frame for animated lenses.
  The first opening requests a missing preview. Reload requests a fresh one.
- `scene_render` renders the saved source to a new video in `output_dir`.
  Return one `{"type":"video","path":"clip.mp4"}` item in `outputs`. Wunjo saves
  a unique copy in the project, adds it to the media bin and clears this job's
  temporary directory. Never modify the input or a previous render.
- `scene_open` opens the source in its editor and returns an empty `outputs`
  array. Launch independently of the short-lived job and its working directory.

The viewer's free camera is for inspection and PNG snapshots. Rendering uses
the camera and timing in the source project. Playback and snapshots do not
invoke the plugin. Dropping a source in the bin never requests a video.

### Generators (`target: generator`, since 3.1)

A generator makes something from nothing: a voiceover from a text, music from a
description. It has no clip to sit on, so it works through a **card in the
chat**: right-click the timeline → *Plugins* → the card,
and it appears in the conversation, ready to fill in. In that menu every plugin
is one entry under its own name: a single row when it offers one thing, a
submenu of its effects and cards when it offers several, ending with
**Update** when wunjo.online lists a newer release of it. The card is only the
form and its Generate button. Each run is a job card of its own below it, with
its progress and its end, so the form stays editable and every run keeps its
line. Cards are saved with the project's chat and come back when it is opened.

The cards are the manifest's `generate` list. A plugin that makes several
things brings a card for each, the way it brings several effects; each card
has an `id` (lowercase letters, digits and dashes, unique in the plugin), a
`title` and its own `fields`:

```json
"generate": [
  {
    "id": "voiceover",
    "title": "Voiceover",
    "fields": [
      { "key": "text",   "type": "text", "label": "Text", "placeholder": "What to say." },
      { "key": "voice",  "type": "enum", "label": "Voice", "options": ["design", "registered"],
        "labels": ["Describe", "Library"], "default": "design" },
      { "key": "design", "type": "text", "label": "Describe the voice", "compact": true, "show_if": {"voice": "design"} },
      { "key": "set",    "type": "set",  "label": "Library", "kind": "", "show_if": {"voice": "registered"} }
    ]
  }
]
```

| Type | Shows as | Value |
|---|---|---|
| `text` | a box five lines tall, two with `compact` | the text |
| `string` | one line | the text |
| `enum` | tabs, one per option, labelled by `labels`; a drop-down list from five options up | the chosen option |
| `set` | the plugin's library of presets of `kind`: a list over the card with listen and delete on every row, and **Upload** at the bottom, which registers a file (`action: "analyse"`) | the preset's json path |
| `number` | a slider from `min` to `max` in steps of `step`, with the value beside it; a spin box when no range is given | the number |
| `bool` | a check box | true/false |
| `media` | a slot with a thumbnail. `accept: "image"` takes a file or the current frame of the project monitor (saved as PNG in the project's `plugin-frames/<id>/`); `accept: "video"` takes a file or the clip selected on the timeline | a path, or `{"path", "in", "out"}` for a timeline clip, `in`/`out` in project frames |
| `media_list` | entries the user adds one by one: an add button per kind in `items` (`{"key", "accept", "max", "label"}`), each gone once its kind is full. Entries are named key + number (`image1`, `video1`) and keep the name when another is removed, so a text that mentions `@image2` stays right. With `"max_by": {"model": {"gemini-omni": 7, "kling-o1": 0}}` how many a kind takes follows another field of the card; a value not listed keeps `max`, which is also the highest number a name gets. Entries over the limit after that field changes are kept but marked, and the card does not run until they are removed (since 3.1) | `{"image1": path, "video1": {"path", "in", "out"}}` |

A card with `"place": "bin"` makes material rather than part of the edit (a
picture to use as a reference): its result goes into the bin only, never onto
the timeline, whoever presses Generate.

An item in a `media_list` can use `"accept": "audio"` to select an audio file.

`show_if` shows a field only while another field has the given value.
`hide_if` hides it while that value is selected. Use one condition per field.
Hidden values remain on the card, so the plugin should ignore them when they do not apply.
`required` keeps Generate shut while the field is empty; `text` and `set`
fields are required unless they say `false`, a `media` field only when it says
`true`. Title, labels, placeholders and action labels go through the
application's catalog, so a first-party plugin's card is translated with the
editor.

A card can also offer **actions**: buttons next to Generate that ask the plugin
something and show its answer on the card, without making anything and without
a job in the chat. The price of a paid run is the usual one:

```json
"actions": [
  { "id": "price", "label": "Price", "gate": true },
  { "id": "credits", "label": "Credits" }
]
```

The entry script gets `input.action` set to the action's `id` (with
`generator` and `fields` as for a run) and answers with
`result:{"ok": true|false, "message": "…", "outputs": [], "place": "none"}`. The
`message` is shown on the card while the values it was asked about stay the
same; a web address in it is shown as a link. A price answer should also carry
the numbers, `"price": 14, "balance": 646`: without `price` the editor cannot
hand the agreed price to the run or count an assistant's allowance. A card with a `gate: true` action goes in two steps: the action's button
first (Calculate); once it has answered `ok`, its sentence shows with Cancel
and Generate. Changing a field, pressing Cancel or running the card brings the
first step back.

Generate runs the entry script with

```json
"input": { "action": "generate", "generator": "voiceover", "fields": { "text": "…", "voice": "design", "design": "…" }, "clips": [] }
```

where `generator` is the `id` of the card that was run, and expects the usual
`result:` with the media in `outputs`, optionally `sets` (see *Recorded sets*).
A `message` in the result is added to the line that says the job is done. The result goes into the bin under a folder named after
the card, and onto the timeline at the playhead as it was when Generate was
pressed: on the first audio (or video) track with room there, or on a new one.
A video with sound goes in as both halves, grouped, each on a track of its kind.

An assistant uses the same cards over MCP: `generator_cards` reads what is
filled in, `generator_card_create` adds a card filled in without running it
(its `generator` argument picks the card by `id`, the first one when empty),
`generator_card_set` changes fields, `generator_card_action` presses one of
the card's actions and returns its answer, `generator_card_run` presses
Generate (`place="bin"` keeps the result off the timeline). The card says when
the assistant filled it in. `cancel_plugin_job` stops a local plugin's job; an
online one (a plugin with a `provider`) is not stopped, since its provider
finishes and charges it anyway.

**Paid runs** (since 3.1). A run that is priced first (a `gate`, on a card or
an effect) and asked for by an assistant does not start on the assistant's
word: the editor shows the user the plugin's price sentence in a window and
runs it only when they press Generate. The user may instead give the assistant
an allowance (`spending_allowance` over MCP): up to N credits of one plugin
spent without a window, counted by the editor from the `price` numbers, shown
in the chat with Revoke, forgotten when the editor closes; a failed run gives
its share back. A plugin that prices its runs is not started with `run_plugin`.

Every run's `input` says who started it, for the plugin to pass on to its
service: `"started_by": "user" | "assistant"` and, for an assistant's paid run,
`"confirmed_by": "user" | "allowance"`. A priced run also carries
`"confirmed": {"price": N}`, the price the user agreed to: the plugin must not
charge more, and should refuse with a sentence when its fresh price is higher.

### Files in the cloud (`library`, since 3.1)

A plugin that makes its results on a server can let the user take them back
later, for example after the editor was closed during a run. The `library` file
describes the list of the user's files in the same format as the services of
the *Online Resources* tab (`portable/data/resourceproviders/README.md`), with
a few keys of its own:

```json
{
    "name": "Online Toolkit",
    "homepage": "https://wunjo.online/account",
    "type": "mixed",
    "integration": "buildin",
    "api": {
        "root": "%param:server%",
        "rootDefault": "https://api.wunjo.online",
        "rootEnv": "WUNJO_API_URL",
        "search": {
            "perPage": 50,
            "paging": { "param": "to", "field": "created_at" },
            "req": {
                "path": "/v1/jobs", "method": "GET",
                "header": [{ "key": "Authorization", "value": "Bearer %key%" }],
                "params": [
                    { "key": "limit", "value": "%perpage%" },
                    { "key": "from", "value": "%from%" },
                    { "key": "to", "value": "%to%" }
                ]
            },
            "res": {
                "format": "json", "list": "jobs", "id": "id",
                "name": "params.prompt", "nameAlt": "params.text",
                "date": "created_at", "group": "module", "status": "status",
                "contentType": "result.content_type", "fileName": "result.file_name",
                "downloadUrl": "result.url"
            }
        }
    },
    "groups": { "text-to-video": "Text to video", "music": "Music" }
}
```

- `%key%` is the plugin's stored API key, `%param:<key>%` a value from its
  settings tab, `rootDefault` the address when that value is empty or the
  setting is not declared, `rootEnv` an environment variable that overrides
  the address.
- `%from%` and `%to%` are the dates chosen on the tab (`yyyy-MM-dd`); a
  parameter that comes out empty is not sent.
- `paging` lists by cursor: page N asks with the `field` of the last item of
  page N-1 in `param`.
- `status` other than `done` shows the file as still being made.
- `groups` names the tools: the filter on the tab, the line under each file and
  the bin folder an imported file goes into, the same folder a run of that card
  uses. The names are translated like card titles.

The editor sends the requests itself; the plugin's script is not run. Nothing
is asked for until the user opens the tab or picks the plugin there. The list
shows the first frame of each video; a file is downloaded into the project's
`plugin-results` folder only when it is previewed, imported or dragged, and
only once. An assistant reaches the same list over MCP with `online_services`,
`online_search` and `online_import`.

### Parameters (auto-generated dialog)

Each entry renders one form row before the plugin runs:

```json
{ "key": "quality", "type": "enum", "label": "Quality",
  "options": ["fast", "best"], "default": "fast" }
```

Types: `string`, `number` (`min`/`max`/`step`), `bool`, `enum` (`options`),
`file` (`filter`). Values are passed to the plugin in `job.json → params`.

Use `params` for install-wide settings (device, quality, an API model name).
Anything the user tunes **per clip** belongs in an effect instead — there it is
keyframable on the effect timeline.

### A plugin can bring its own

```json
"effects": ["effects/liveportrait.xml"]
```

Each entry is a normal Wunjo effect XML shipped inside the plugin folder. While
the plugin is installed the editor keeps a copy in its effects folder
(`<AppData>/effects/<effect-id>.xml`, stamped with the owning plugin id), so the
effect behaves like any other one — drag it on a clip, keyframe its parameters,
save it in the project. Uninstalling the plugin deletes those copies; the
effects the user saved themselves live in the same folder and are never touched.

Rules the packer and the importer enforce:

* the file must sit inside the plugin folder and hold a single `<effect>` root;
* `id` must be the plugin id or start with `<plugin-id>.` — a plugin cannot
  shadow a built-in effect, and a project that outlives the plugin still shows
  where the effect came from;
* `tag` names the MLT service the effect is built on, and that service must
  exist on the user machine or the effect is skipped.

Plugin effects are listed under **Plugins** in the effect list, and cannot be
edited or deleted from there — they belong to the plugin.

**A plugin that brings an effect works through it.** Its menu entry (the clip
▸ *Plugins* submenu, or the detected-face box for `target: face`)
adds the effect instead of launching the entry script: the user sets it up and
keyframes it on the clip, and the plugin renders from those values later. Only a
plugin without effects runs its script straight from the menu.

Each effect is offered on the clips it can sit on (since 3.1): a sound effect
(`type="customAudio"`) on a clip that has sound, a picture effect on a clip on a
video track — so a plugin with `target: ["audio", "video"]` can bring effects of
both kinds, each offered only where it can work.

Besides the usual parameter types an effect may take `type="text"` (since 3.1):
a plain multi-line box for what the plugin should say or make, with the
`<comment>` as its placeholder. `compact="1"` makes it two lines tall, for a
phrase rather than a script.

Where an effect's render lands depends on what comes back, not on the clip it
sits on. The file goes into a bin folder named after the effect, and, for an
effect on a timeline clip, also at the clip's position. A video result gets a
new video track above the clip. An audio-only result uses a track below the
source audio with room for the entire result, or gets a new track there. A
file with both gets a new track for each stream type. So an
effect on a video clip may return `{"type": "audio"}` (Foley does): the sound
starts where the clip starts and the clip itself is left alone. Make the
result as long as the clip, `(out - in + 1) / project.fps` seconds; the editor
does not trim or pad it.

The render button is a `pluginjob` parameter. The same parameter can instead
ask the plugin a question and show the answer under itself, and a render
button can wait for that answer:

```xml
<parameter type="pluginjob" name="vv_price">
    <name>Price</name>
    <jobparam name="action">price</jobparam>
</parameter>
<parameter type="hidden" name="vv_result" default=""/>
<parameter type="pluginjob" name="vv_generate">
    <name conditional="Generate again">Generate into the bin</name>
    <jobparam name="key">vv_result</jobparam>
    <jobparam name="gate">price</jobparam>
</parameter>
```

The question runs the entry script with the effect's usual job plus
`input.action`, and the plugin answers with
`result:{"ok": true|false, "message": "…", "outputs": [], "place": "none"}`.
With `gate`, Generate stays shut until that action has answered `ok` for the
effect as it is now; changing a parameter or the clip's length shuts it again.

For a `face` plugin, mark the parameter that holds the face with
`wunjo_fill="face"` and the editor fills it with that face's track (the same
animated rectangle Hide Face uses) when the effect is applied from a face box:

```xml
<parameter type="animatedrect" name="lp_face" default="50% 50% 25% 25%"
           opacity="false" wunjo_fill="face">
    <name>Face</name>
</parameter>
```

#### A region and what works inside it

Keep "where it happens" apart from "what happens". An effect that declares

```xml
<effect … id="liveportrait" wunjo_requires="liveportrait.region">
    <parameter type="hidden" name="lp_region" wunjo_fill="region"><name>Head region</name></parameter>
```

is applied together with `liveportrait.region`: the region effect gets the face
track, both get the same id in their `wunjo_fill="region"` parameter, and each
keeps its own keyframe timeline — the region can be corrected without touching
the animation. The required effect is never offered on its own in the menus (it
stays in the effect list for manual use), and it must be shipped by the same
plugin. Removing either half removes the other in the same undo step; a region
another effect still works inside stays. When a clip carries more than one pair
of the same plugin, the effect stack adds the first four characters of the
shared id to both names ("Face Region a3f9", "Face Swap a3f9").

#### Recorded sets

A parameter declared as

```xml
<parameter type="urllist" paramlist="%pluginSets:expression" name="lp_set">
    <name>Expression source</name>
</parameter>
```

behaves like Shape Alpha's resource: the list offers the sets recorded for this
plugin in the current project, and the pen next to it opens the panel where a
video or a photo is analysed into a new one. The word after the colon is the
*kind* of set the parameter wants; a plugin that records several kinds (a
face to swap in, an expression to copy) keeps them apart by it, and describes
each in the manifest's `sets` block (label, button text, file filter, detail
column). A plugin with one kind writes a single flat `sets` block and leaves
the colon off.

Sets are stored in `<projectDataFolder>/plugin-sets/<plugin-id>/<source_hash>.json`
— filed under the hash of the media they were made from, so analysing the
same file twice updates one set instead of piling up copies. They travel with
the project, and the panel imports and exports them to move one between
projects instead of analysing the same performance twice. The name shown in
lists is the source file's name; the user can rename a set, and a second set
of the same kind with the same name gets a number.

The editor asks the plugin for a set by running it with

```json
"input": { "action": "analyse", "source": "/abs/driving.mp4", "kind": "expression" }
```

and expects a json output holding either `values` — one value per frame,
keyed by the effect's parameter names — or `data`, a plain description of
what was analysed (a face embedding, a track's length):

```json
{"source": "/abs/driving.mp4", "fps": 25.0, "count": 137,
 "values": {"lp_pitch": [0.0, 0.4, …], "lp_yaw": [0.0, -0.2, …]}}
```

Picking that set does not touch the effect's keyframes: the effect stores the
set file, and the plugin reads it when it renders. Keyframes stay the user's
own, for motion added on top of the recording.

A set can come with a picture. Two photos both called `portrait.jpg` are the
same word in a list and two different people in a picture, so the analysis may
return more than the json:

```json
{"outputs": [{"type": "data", "path": "/abs/work/face_preset.json"},
             {"type": "image", "path": "/abs/work/poster.png"},
             {"type": "animation", "path": "/abs/work/preview.gif"}]}
```

`image` is shown next to the name in the panel and in the effect's list —
crop it to what matters (the face, not the room around it); `animation` is
shown below the panel's list when the set is selected, for a recording that
moves. Both are optional. When a plugin sends neither, the editor makes a
still from the source itself (the photo, or the first frame of the video).

An `audio` output is kept next to the set as `<source_hash>.wav` (since 3.1):
the stretch of speech a voice set was measured from, for a plugin that needs
the sound itself later and not only the numbers. The plugin finds it beside
the set file it is given (`os.path.splitext(set)[0] + ".wav"`); it moves with
the set on export and import and goes with it on delete.

A render can leave a set behind too (since 3.1). Next to its `outputs`, the
result of an effect's Generate or of a generator's run may carry `sets` — each entry what an analysis
would have returned, with the name to show:

```json
{"outputs": [{"type": "audio", "path": "/abs/work/voiceover.wav"}],
 "sets": [{"name": "calm older man", "kind": "",
           "outputs": [{"type": "data", "path": "/abs/work/voice.json"},
                       {"type": "audio", "path": "/abs/work/voice.wav"}]}]}
```

The editor files each one exactly as it files an analysis, and says so in the
message. Voiceover uses it to keep a voice it made up from a description, so
the next clip can be spoken by the same person.

A model that cannot run while MLT plays (LivePortrait, diffusion, …) still gets
an effect: build it on a neutral service (e.g. `brightness` with a fixed
`level=1`, which leaves the image untouched) and use it to hold the parameters
and keyframes the plugin reads when it renders.

### Skills and loops for the assistant (`guidance`)

A plugin knows best how its own cards and effects are used, so it can teach the
assistant: markdown skills (one piece of craft each) and loops (a whole job as
numbered steps), in the same format as the editor's built-in ones
(`portable/data/guidance/README.md`).

```json
"guidance": {
  "skills": ["guidance/skills/ugc-script.md"],
  "loops":  ["guidance/loops/ugc-ad.md"]
}
```

Each file opens with a header whose `name` is the file name:

```markdown
---
name: ugc-script
description: One line saying when to use it — the assistant picks by this line.
---
```

While the plugin is installed they are in the chat's *Skills* and *Loops* lists
with the plugin's icon, and over MCP `list_skills` / `list_loops` show them with
`source: plugin <id>`. Editing one keeps the user's own copy; deleting one hides
it; uninstalling the plugin takes them away. A built-in of the same name always
wins, so `pack.py` refuses such a name. An editor that predates this field
ignores it: the plugin works, its guidance just does not appear.

## Application version range

`manifest_version` pins the shape of `plugin.json`. `min_app_version` and
`max_app_version` pin the editor behind it — the tools, effect parameters and
job fields a plugin calls only exist from some release on, and change in later
ones. Each bound is optional and is simply not checked when absent:

| `min_app_version` | `max_app_version` | Runs on |
|---|---|---|
| — | — | any version (the normal case) |
| `3.1` | — | 3.1 and anything newer |
| — | `3.4` | 3.4 and anything older |
| `3.1` | `3.4` | 3.1 up to and including 3.4 |

Both are dotted numbers: `"3"`, `"3.1"`, `"3.1.2"`. Missing components count as
zero, so `3.1` and `3.1.0` are the same release. Anything else — `"3.x"`,
`"v3.1"`, `">=3.1"` — is rejected when the plugin is packed and when it is
imported, because a bound that parses as zero would silently block every
version.

Outside its range the plugin still appears in the list, but installing and
running it refuse with one sentence naming the version it wants. Prefer leaving
`max_app_version` out: set it only once a later release is *known* to break the
plugin, otherwise every editor update turns working plugins off.

## Install / Uninstall

Installing (from **Settings ▸ Plugins ▸ Load Plugins**) copies the plugin tree
into the user data folder (`<AppData>/plugins/<id>/`); each installed plugin then
gets its own settings tab where its environment, model downloads and API key are
managed (like the built-in Speech To Text / Object Detection tabs). For a
`local` plugin with a non-empty
`requirements.txt`, builds its environment on first run. Uninstalling from
**Settings ▸ Plugins** removes that folder **and** the plugin's private venv
(`venv-<id>`), its downloaded `models/` and the effects it brought, so
nothing is left behind; the shared venv is never touched. Bundled reference plugins can be disabled but not
deleted (they reappear from the read-only install location).

## Entry-point contract

The editor runs:

```
<python> <entry> --job /path/to/job.json
```

`job.json` the editor writes:

```json
{
  "job_id": "…",
  "plugin_id": "stub-video",
  "input": { "clips": [ { "bin_id": "3", "path": "/abs/in.mp4", "in": 0, "out": 125 } ],
             "face": { "rect": [0.4,0.2,0.2,0.3], "position": 87 } },
  "params": { "quality": "fast" },
  "output_dir": "/abs/work",
  "project": { "fps": 25.0, "width": 1920, "height": 1080 },
  "ffmpeg": "/abs/ffmpeg"
}
```

`input.clips` is a list (one element unless `input.multiple`); `input.face` is
present only for `face` plugins.

The plugin talks back over **stdout, one directive per line** (everything else is
ignored; use stderr for logs):

```
progress:<0-100>            # optional, may repeat
info:<message>              # optional status line, may repeat
need:{"kind":"api_key","provider":"runway"}   # optional; abort with an actionable request
result:{"outputs":[{"type":"video","path":"/abs/out.mp4"}]}   # final line on success
```

Exit codes: `0` ok (must have printed `result:`), `2` bad input, `3` missing key,
`4` missing model, `5` out of memory, `1` other error.

## Packing

```
python pack.py stub-video            # → dist/stub-video-1.0.0.wmplugin
python pack.py --all                 # pack every plugin folder here
python pack.py --check stub-video    # validate the manifest without packing
python pack.py --debug online-toolkit # → dist/online-toolkit-1.0.0-debug.wmplugin
```

A `debug.json` next to the manifest holds keys that replace the manifest's own
in a build for the plugin's author only, such as a setting with the address of
a test server that users must not see. `--debug` packs that build;
`debug.json` never goes into an archive. Both builds have the same `id`, so
installing one replaces the other.
