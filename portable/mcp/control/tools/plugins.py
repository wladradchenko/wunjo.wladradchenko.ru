"""AI plugins (.wunjoplugin): discover option schemas and run headless.

Plugins are user-installed processors (video/audio/face/generator/prompt). Each
declares its options in its manifest; list_plugins exposes those schemas so
the assistant can fill parameters and launch jobs without any dialog.
"""

from __future__ import annotations

import json
import time

from mcp.server.fastmcp import Context

#: How long run_plugin waits for a plugin before handing the job back to be
#: followed. Long enough for the analyses that take minutes — registering a
#: face, measuring a voice — and short enough that a stuck one does not hold
#: the conversation.
WAIT_SECONDS = 600
#: How long a paid run waits here for the user to answer the editor's question.
CONFIRM_SECONDS = 180

#: Plugins whose guidance this session has already been pointed at. The line
#: is worth saying the first time a plugin is used, not on every card.
_GUIDANCE_TOLD: set[str] = set()


def _plugin_guidance(app, plugin_id: str) -> dict:
    """The skills and loops a plugin brings that are in the library now.

    Read from its manifest ("guidance"), less the ones the user deleted or a
    built-in of the same name shadows — get_skill would answer with something
    else, or nothing, for those.
    """
    manifest = next((p for p in app._call("scriptListPlugins") or [] if p.get("id") == plugin_id), None)
    guidance = (manifest or {}).get("guidance") or {}
    found = {}
    for kind, call_list in (("skills", "scriptListSkills"), ("loops", "scriptListLoops")):
        names = [path.rsplit("/", 1)[-1][:-3] for path in guidance.get(kind) or [] if path.endswith(".md")]
        if not names:
            continue
        library = set(app._call(call_list) or [])
        source = "plugin " + plugin_id
        names = [n for n in names if n in library
                 and str(app._call("scriptGuidanceSource", kind[:-1], n) or "").startswith(source)]
        if names:
            found[kind] = names
    return found


def _guidance_line(guidance: dict) -> str:
    parts = []
    if guidance.get("skills"):
        parts.append("skills " + ", ".join(guidance["skills"]) + " (get_skill)")
    if guidance.get("loops"):
        parts.append("loops " + ", ".join(guidance["loops"]) + " (get_loop)")
    return "This plugin brings " + " and ".join(parts) + ": read the ones that fit before using its cards."


def _await_job(app, job_id: str, timeout: int) -> dict:
    """Follow a job until it ends, and answer with what the editor knows.

    The editor keeps every job's state and its last sentence; this only asks.
    Polling rather than blocking the editor is deliberate: the waiting belongs
    in this process, so the person using the application keeps a live window.
    """
    deadline = time.monotonic() + timeout
    state = {"state": "running", "percent": 0, "message": ""}
    while True:
        raw = app._call("scriptPluginJobStatus", job_id)
        try:
            state = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (TypeError, ValueError):
            state = {"state": "unknown", "percent": 0, "message": ""}
        # Asked at least once, whatever the timeout: a status question with no
        # waiting in it is still a question.
        if state.get("state") in ("done", "failed", "unknown"):
            # "unknown" means the editor never started this job, or has
            # forgotten it — waiting would be waiting for nothing.
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    state.setdefault("state", "running")
    state.setdefault("percent", 0)
    state.setdefault("message", "")
    return state


def _await_spend(app, request: int, timeout: int) -> dict:
    """Wait for the user's answer to a paid run (or an allowance) in the editor."""
    deadline = time.monotonic() + timeout
    while True:
        raw = app._call("scriptSpendState", int(request))
        try:
            state = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (TypeError, ValueError):
            state = {"state": "failed", "message": "unreadable answer"}
        if state.get("state") != "waiting" or time.monotonic() >= deadline:
            return state
        time.sleep(1.0)


def _paid_run(app, answer: str, what: str, retry: str) -> str:
    """Follow a run that answered "gate:" or "confirm:" instead of a job id;
    an empty string when it was neither."""
    if answer.startswith("gate:"):
        return f"ERROR: {what} costs credits and is priced first. {retry}"
    if not answer.startswith("confirm:"):
        return ""
    state = _await_spend(app, int(answer[8:]), CONFIRM_SECONDS)
    name = state.get("state")
    if name == "waiting":
        return ("The editor is asking the user to confirm the price. Tell them the price and what it is for; "
                "call this tool again to keep waiting for their answer.")
    if name == "declined":
        return "The user declined: nothing was run or charged. Do not run it again unless they ask."
    if name == "stale":
        return f"ERROR: the settings changed since the price was named; nothing was run. {retry}"
    if name != "accepted" or not state.get("job"):
        return f"ERROR: {state.get('message') or 'the run did not start'}"
    job_id = state["job"]
    via = " (within the allowance the user gave)" if state.get("by") == "allowance" else ""
    job = _await_job(app, job_id, timeout=5)
    if job["state"] == "failed":
        return f"ERROR: {job['message']}"
    if job["state"] == "done":
        return job["message"] or "Finished."
    return (f"Started{via} (job {job_id}). Follow it with plugin_job_status(\"{job_id}\"); its last sentence says "
            "what was charged and what is left — tell the user.")


def _mention_media(app, ref: str, job_id: str = "", timeout: int = 25) -> dict:
    """Resolve an actual chat reference in the editor. Never widen a stale range."""
    if not ref.startswith("ref:"):
        raise ValueError("Expected the ref from a chat mention.")
    deadline = time.monotonic() + timeout
    while True:
        raw = app._call("scriptMentionMedia", ref, job_id)
        result = json.loads(raw) if isinstance(raw, str) else raw
        if not result or result.get("error"):
            raise ValueError((result or {}).get("error") or "Media preparation failed.")
        if result.get("state") == "done" and result.get("path"):
            return result
        if result.get("state") != "running" or not result.get("id"):
            raise ValueError("No usable media returned for this mention.")
        if time.monotonic() >= deadline:
            return result
        job_id = result["id"]
        time.sleep(.25)


def _ready_mention(app, ref: str) -> dict:
    media = _mention_media(app, ref, timeout=WAIT_SECONDS)
    if media["state"] != "done":
        raise ValueError(f"Media still rendering. Poll prepare_mentioned_media({ref!r}, job_id={media['id']!r}).")
    return media


def _card_inputs(app, values: dict) -> str:
    # Resolve only explicit markers, including inside multi-reference fields.
    # A prompt containing a file name or ref string always stays literal text.
    resolved = {}

    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            if set(value) == {"mention"}:
                ref = value["mention"]
                if ref not in resolved:
                    resolved[ref] = _ready_mention(app, ref)["path"]
                return resolved[ref]
            return {key: visit(item) for key, item in value.items()}
        return value

    return json.dumps(visit(values))


def register(mcp, helpers):

    @mcp.tool()
    def prepare_mentioned_media(ctx: Context, ref: str, job_id: str = "") -> dict:
        """Resolve a user-sent ref:… for a generator or file input. Use the returned path as the field value.
        Bin media returns the original. A timeline clip or subclip exports only its source range.
        A zone renders the composite with all visible tracks. No plugin launch or timeline changes.
        For running state poll with the same ref and returned id as job_id. Never fall back to the full source.
        """
        return _mention_media(helpers.get_resolve(ctx)._app, ref, job_id)


    @mcp.tool()
    def plugin_job_status(ctx: Context, job_id: str) -> str:
        """How a plugin run or a render is doing, and what it said.

        Args:
            job_id: The id run_plugin or generate_effect answered with.

        Returns "running NN%", the plugin's own closing sentence, or the reason
        it stopped. A render takes minutes: ask again rather than assuming.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            state = _await_job(app, job_id, timeout=0)
            if state["state"] == "unknown":
                return f"ERROR: no job '{job_id}' in this editor."
            if state["state"] == "running":
                return f"running {state['percent']}% — {state['message']}"
            if state["state"] == "failed":
                return f"ERROR: {state['message']}"
            return state["message"] or "finished"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def cancel_plugin_job(ctx: Context, job_id: str) -> str:
        """Stop a local plugin's job (a voice, a face, a lip sync) whose result
        is no longer wanted, so the user's machine is free again.

        A render still waiting for its plugin is dropped from the queue. An
        online job cannot be cancelled: it runs on the provider's servers and
        is paid once it has started — wait for it instead.

        Args:
            job_id: The id run_plugin, generator_card_run or generate_effect
                answered with.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            reason = app._call("scriptCancelPluginJob", job_id)
            return f"ERROR: {reason}" if reason else "Cancelled."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def list_plugins(ctx: Context) -> str:
        """Every installed plugin's own manifest, as its author wrote it.

        Read this before touching any plugin — a user can write their own, and
        the manifest is what says what it is for, what it takes and what it
        makes. Fields vary by plugin; the ones always there are id, name,
        description, kind (local/api), target and params.

        How the editor drives them:
          - a plugin that declares "effects" works THROUGH them: apply the
            effect (apply_face_effect for a face, add_effect otherwise) instead
            of running the plugin. An effect with "wunjo_requires" needs that
            effect applied first.
          - a plugin with a "sets" block reads something recorded beforehand (a
            voice, a face to swap in). Record it with
            run_plugin(action="analyse", source="/abs/file"), then name the set
            in the effect's parameter with set_effect_param.
          - a plugin with target "generator" and a "generate" list makes
            something from nothing (a voiceover from a text): each entry is a
            card in the chat, with its own id and fields. generator_card_create
            puts one there filled in, generator_card_run presses its Generate.
          - a "prompt" command puts editable text in the chat. Follow the
            named plugin's skills and call run_plugin with their params.
            Omit clip and action for a new scene.
          - only a plugin without effects is launched with run_plugin.
          - a plugin with "guidance" brings skills and loops on how its cards
            and effects are best used; read them (get_skill, get_loop) before
            working with it.
        """
        try:
            plugins = helpers.get_resolve(ctx)._app._call("scriptListPlugins") or []
            if not plugins:
                return "No AI plugins installed."
            return json.dumps(list(plugins), indent=2, default=str)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def plugin_status(ctx: Context, plugin_id: str) -> str:
        """Preflight a plugin BEFORE running it: is it ready, and if not, what's missing?

        Returns JSON: installed, kind, target, provider, api_key_set, venv/venv_ready,
        models[], missing[] (e.g. "api_key", "deps", "models", "plugin"), ready.

        ALWAYS call this before using a plugin. If it is not ready, do not give
        up and do not send the user to the settings: call install_plugin and it
        will be made ready. Only an API key still has to come from the user.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            status = app._call("scriptPluginStatus", plugin_id)
            if not status:
                return "{}"
            status = dict(status)
            guidance = _plugin_guidance(app, plugin_id)
            if guidance:
                status["guidance"] = guidance
                _GUIDANCE_TOLD.add(plugin_id)
            return json.dumps(status, default=str)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def install_plugin(ctx: Context, plugin_id: str) -> str:
        """Make a plugin ready to use: build its environment, fetch its weights.

        A plugin arrives as a manifest and a script; what it needs to actually
        work is downloaded the first time somebody wants it. Call this when
        plugin_status reports "deps" or "models" missing, then poll
        plugin_status until ready is true — it takes minutes, not seconds, and
        several gigabytes may be on their way. Tell the user it is happening.

        Args:
            plugin_id: Plugin id from list_plugins.
        """
        try:
            ok = helpers.get_resolve(ctx)._app._call("scriptInstallPlugin", plugin_id)
            if not ok:
                return f"ERROR: plugin '{plugin_id}' is not installed."
            return (f"Preparing '{plugin_id}' — building its environment and downloading "
                    "what it needs. Poll plugin_status until ready is true.")
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def list_plugin_sets(ctx: Context, plugin_id: str, kind: str = "") -> str:
        """What a plugin has recorded so far — faces, voices, performances.

        An effect that reads a set wants the FILE, not the name: take "file"
        from here and write it into the effect's set parameter with
        set_effect_param. Record a new one with
        run_plugin(action="analyse", source=..., kind=...).

        Args:
            plugin_id: Plugin id from list_plugins.
            kind: Narrow to one sort, using a key from the manifest's "sets"
                (e.g. "face"). Empty lists everything the plugin has.
        """
        try:
            sets = helpers.get_resolve(ctx)._app._call("scriptListPluginSets", plugin_id, kind) or []
            if not sets:
                return (f"'{plugin_id}' has nothing recorded yet. Use "
                        "run_plugin(action=\"analyse\", source=..., kind=...) first.")
            return json.dumps([dict(s) for s in sets], indent=2, default=str)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_cards(ctx: Context) -> str:
        """The generator cards in this chat (Voiceover and the like), with what
        is filled in each.

        A generator plugin makes something from nothing — a voiceover from a
        text. Its form is a card in the chat that the user and you fill in
        together. Read the cards before asking the user for what they already
        typed. Each entry: id, name, plugin, values, collapsed, author.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            return app._call("scriptGeneratorCards") or "[]"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_card_create(ctx: Context, plugin_id: str, values: dict | None = None,
                              generator: str = "") -> str:
        """Put a generator's card in the chat, filled in, WITHOUT running it.

        The user sees every parameter before anything is made. Tell them what
        you put in it, then run it with generator_card_run when they agree (or
        straight away if they already asked for the result). list_plugins shows
        each plugin's cards under "generate", each with an "id" and its fields.

        Args:
            plugin_id: A plugin with target "generator", e.g. "voice-toolkit".
            values: Use {"mention": "ref:…"} as a media field value for a chat reference.
                Other field values by key, e.g. {"text": "...", "voice": "design",
                "design": "a calm older man"} or {"voice": "registered",
                "set": "<preset file from list_plugin_sets>"}.
            generator: Which of the plugin's cards, by its "id" under
                "generate" (e.g. "voiceover"). Empty takes the first one.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            card = app._call("scriptGeneratorCardCreate", plugin_id, generator or "", _card_inputs(app, values or {}))
            if not card:
                if generator:
                    return f"ERROR: '{plugin_id}' has no card '{generator}' under \"generate\"."
                return f"ERROR: '{plugin_id}' is not an installed generator."
            answer = f"Card {card} is in the chat with these values. Run it with generator_card_run(\"{card}\")."
            if plugin_id not in _GUIDANCE_TOLD:
                _GUIDANCE_TOLD.add(plugin_id)
                guidance = _plugin_guidance(app, plugin_id)
                if guidance:
                    answer += "\n" + _guidance_line(guidance)
            return answer
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_card_set(ctx: Context, card_id: str, values: dict) -> str:
        """Change fields of a generator card; the user sees the change.

        Args:
            card_id: From generator_cards or generator_card_create.
            values: Only changed fields. For a mentioned media input use {"mention": "ref:…"} as its value.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            ok = app._call("scriptGeneratorCardSet", card_id, _card_inputs(app, values or {}))
            return "Updated." if ok else f"ERROR: no card {card_id} in this chat."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_card_action(ctx: Context, card_id: str, action: str) -> str:
        """Press one of a card's own buttons (its "actions" under "generate"),
        such as "price" or "credits", and read what the plugin answered.

        Nothing is made and nothing is charged. A card whose action says
        "gate": true cannot be run until that action has answered yes for the
        values now on the card; change a field and it has to be asked again.
        The answer of "price" names the price and the balance: tell the user
        both before running.

        Args:
            card_id: From generator_cards or generator_card_create.
            action: The action's "id", e.g. "price".
        """
        try:
            app = helpers.get_resolve(ctx)._app
            seq = app._call("scriptGeneratorCardAction", card_id, action)
            if not seq:
                return f"ERROR: no card {card_id} in this chat."
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                raw = app._call("scriptGeneratorCardAnswer", card_id) or "{}"
                answer = json.loads(raw) if isinstance(raw, str) else dict(raw)
                if answer.get("seq") == seq:
                    head = "OK" if answer.get("ok") else "NO"
                    return f"{head}: {answer.get('message') or ''}".strip()
                time.sleep(1.0)
            return "ERROR: the plugin did not answer in time."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_card_fold(ctx: Context, card_id: str, collapsed: bool = True) -> str:
        """Fold a generator card to one line, or open it again."""
        try:
            app = helpers.get_resolve(ctx)._app
            ok = app._call("scriptGeneratorCardFold", card_id, bool(collapsed))
            return "Done." if ok else f"ERROR: no card {card_id} in this chat."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generator_card_run(ctx: Context, card_id: str, place: str = "timeline") -> str:
        """Press Generate on a card, as the user would.

        The run is a job card of its own below the form. The result goes into
        the project bin and, with place "timeline", onto the timeline at the
        playhead: audio on an audio track with room there or a new one, a video
        on a video track, and its sound, when it has any, on an audio track
        grouped with it. Move the playhead first (seek_to) if it should start
        somewhere else. Use place "bin" for what is not part of the edit yet:
        a voice sample, a trial take, a picture to use as a reference. A card
        whose manifest says "place": "bin" (the image cards) always goes to
        the bin.

        A paid card (its action says "gate") needs generator_card_action with
        that action first. Then the editor asks the user to confirm the price
        in a window, unless they gave an allowance (spending_allowance): this
        waits for their answer. Their words in the chat are not that answer.

        Args:
            card_id: From generator_cards or generator_card_create.
            place: "timeline" (default) or "bin".
        """
        try:
            if place not in ("timeline", "bin"):
                return "ERROR: place is \"timeline\" or \"bin\"."
            app = helpers.get_resolve(ctx)._app
            job_id = app._call("scriptGeneratorCardRun", card_id, place)
            if not job_id:
                return f"ERROR: no card {card_id} in this chat."
            job_id = str(job_id)
            if job_id.startswith("gate:"):
                return (f"ERROR: Generate is closed until '{job_id[5:]}' answers yes for these values. "
                        "Call generator_card_action with that action first.")
            paid = _paid_run(app, job_id, "This card", "Call generator_card_action(card_id, \"price\") again.")
            if paid:
                return paid
            state = _await_job(app, job_id, timeout=5)
            if state["state"] == "failed":
                return f"ERROR: {state['message']}"
            if state["state"] == "done":
                return state["message"] or "Finished."
            return (f"Generating (job {job_id}). Follow it with plugin_job_status(\"{job_id}\") "
                    "and tell the user it has started.")
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def generate_effect(ctx: Context, clip_id: int, effect_id: str) -> str:
        """Render what a plugin effect describes — the step that produces media.

        A heavy plugin (a face swap, a lip sync) does not run while the timeline
        plays: its effect holds the settings, and nothing exists until this is
        called. Applying the effect and setting its parameters changes NOTHING
        on its own. Call this last, then wait and check get_media_pool — the new
        clip lands in the project bin, the clip on the timeline is left alone.

        A paid effect (an online one) needs effect_action(clip_id, effect_id,
        "price") first; then the editor asks the user to confirm the price, or
        spends from the allowance they gave, and this waits for that.

        Args:
            clip_id: Timeline clip the effect sits on.
            effect_id: The effect's id, e.g. "face-toolkit.swap".
        """
        try:
            app = helpers.get_resolve(ctx)._app
            job_id = app._call("scriptGenerateEffect", int(clip_id), effect_id)
            if not job_id:
                return (f"ERROR: '{effect_id}' is not on clip {clip_id}, or it is not an "
                        "effect that renders.")
            job_id = str(job_id)
            if job_id.startswith("gate:"):
                return (f"ERROR: this effect costs credits. Ask the price first: "
                        f"effect_action({clip_id}, \"{effect_id}\", \"{job_id[5:]}\"), tell the user, then call this again.")
            paid = _paid_run(app, job_id, "This effect", f"Call effect_action({clip_id}, \"{effect_id}\", \"price\") again.")
            if paid:
                return paid
            # A render can also refuse before it starts — a missing preset, a
            # weight that was never downloaded — and that answer comes back at
            # once. Only a render that is really running is reported as started.
            state = _await_job(app, job_id, timeout=5)
            if state["state"] == "failed":
                return f"ERROR: {state['message']}"
            if state["state"] == "done":
                return state["message"] or f"'{effect_id}' finished."
            return (f"Rendering '{effect_id}' on clip {clip_id} (job {job_id}). It takes "
                    f"minutes; follow it with plugin_job_status(\"{job_id}\") and tell the "
                    "user it has started.")
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def effect_action(ctx: Context, clip_id: int, effect_id: str, action: str = "price") -> str:
        """Press a plugin effect's own question button, such as "price" — what
        rendering it would cost and what is on the account. Nothing is made or
        charged. The answer holds while the effect stays as it is; change a
        parameter and ask again. The effect's panel shows the same answer.

        Args:
            clip_id: Timeline clip the effect sits on.
            effect_id: The effect's id.
            action: The button's action, "price" for the online effects.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            if not app._call("scriptEffectAction", int(clip_id), effect_id, action):
                return f"ERROR: '{effect_id}' on clip {clip_id} has no '{action}' button."
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                time.sleep(1.0)
                raw = app._call("scriptEffectAnswer", int(clip_id), effect_id, action) or "{}"
                answer = json.loads(raw) if isinstance(raw, str) else dict(raw)
                if not answer.get("pending") and answer.get("current"):
                    head = "OK" if answer.get("ok") else "NO"
                    return f"{head}: {answer.get('message') or ''}".strip()
            return "ERROR: the plugin did not answer in time."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def spending_allowance(ctx: Context, plugin_id: str, credits: int = 0) -> str:
        """Ask the user to let you spend up to `credits` of a paid plugin without
        a confirmation per run — when they gave you a task with a budget and do
        not want to be asked each time. The editor shows them a window; the
        allowance is theirs to give, never assumed from the chat. It is counted
        by the editor, shown in the chat, can be revoked, and ends when the
        editor closes. A run that fails gives its credits back.

        Credits are the plugin's own unit: when the user named money, convert or
        ask, and say the number you ask for.

        Args:
            plugin_id: The paid plugin, e.g. "online-toolkit".
            credits: How many; 0 only reads what is left.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            request = app._call("scriptSpendAllowance", plugin_id, int(credits or 0))
            state = _await_spend(app, int(request), CONFIRM_SECONDS)
            name = state.get("state")
            if name == "accepted":
                return f"Allowance: {state.get('left', 0)} credits left for {plugin_id}."
            if name == "declined":
                return "The user declined; each paid run will be confirmed in the editor."
            if name == "waiting":
                return "The editor is asking the user; call this again to keep waiting."
            return f"ERROR: {state.get('message') or 'no allowance'}"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @mcp.tool()
    def run_plugin(ctx: Context, plugin_id: str, clip: str = "", params: dict | None = None,
                   action: str = "", source: str = "", kind: str = "") -> str:
        """Run an installed AI plugin headless (no dialogs).

        Args:
            plugin_id: Plugin id from list_plugins.
            clip: Bin id (from get_media_pool) or a ref:… from chat for the exact requested range. Several
                ids separated by commas when the plugin takes more than one —
                its manifest says so with "input": {"multiple": true}, and
                that is how one reel is cut from several sources. Leave empty
                only for a plugin that makes media out of nothing.
            params: Option values, using the keys list_plugins reports for this
                plugin. Anything left out keeps the plugin's own default.
            action: Use "analyse" to record a file as a set the plugin's effects
                can then use — that is how a face is registered before a swap,
                or a voice before a clone. Leave empty for an ordinary run. Do
                not pass the wording from the manifest's "sets" block here; that
                is a button caption, not a job.
            source: The file "analyse" should read, as an absolute path.
            kind: Which sort of set to record, when the plugin keeps more
                than one — the keys of its manifest's "sets" block, e.g.
                "face" or "expression". Getting this wrong records the
                wrong thing and the effect will not find what it needs.

        The job runs in the background; results appear in the project bin.
        Verify with get_media_pool / render tools when it lands.
        """
        try:
            app = helpers.get_resolve(ctx)._app
            job: dict = {}
            # A plugin knows one job besides its ordinary run: reading a file
            # into a set. The manifest describes that with a button caption —
            # "Register face", "Add audio" — and a caller reading the manifest
            # naturally passes the caption. Take it either way: what was meant
            # is unambiguous once a source file is named.
            if action and action.strip().lower() != "analyse":
                action = "analyse" if source else ""
            if action:
                job["action"] = action
            if source:
                job["source"] = source
            if kind:
                job["kind"] = kind
            wanted = [one.strip() for one in str(clip).split(",") if one.strip()]
            if wanted:
                # The plugin contract wants each file, its bin id and the range —
                # see plugins/README.md. Working that out from bin ids is this
                # tool's job, not the caller's: a plugin handed the wrong shape
                # starts, finds no input and dies without saying why.
                job["clips"] = []
                for one in wanted:
                    if one.startswith("ref:"):
                        media = _ready_mention(app, one)
                        job["clips"].append({"bin_id": media.get("bin_id", ""), "path": media["path"],
                                             "in": 0, "out": max(0, int(media["frames"]) - 1)})
                        continue
                    properties = app.get_clip_properties(one) or {}
                    path = properties.get("url") or properties.get("resource") or ""
                    if not path:
                        return f"ERROR: clip '{one}' is not in the project bin."
                    try:
                        out = max(0, int(properties.get("duration", "0")) - 1)
                    except (TypeError, ValueError):
                        out = 0
                    job["clips"].append({"bin_id": str(one), "path": path, "in": 0, "out": out})
            if params:
                job["params"] = params

            job_id = app._call("scriptRunPlugin", plugin_id, json.dumps(job))
            if not job_id:
                return f"ERROR: plugin '{plugin_id}' not found or invalid input."
            # Wait here for the plugin's own last word. A plugin declines for
            # good reasons — "choose an audio preset first", "a face preset is
            # made from a photo" — and until this waited, the answer was always
            # "started", the refusal went to a message banner nobody was reading
            # and the assistant went on to report work that never happened. The
            # waiting is done in this process, so the editor stays responsive.
            state = _await_job(app, job_id, timeout=WAIT_SECONDS)
            if state["state"] == "failed":
                return f"ERROR: {state['message']}"
            if state["state"] == "running":
                return (f"'{plugin_id}' is still running ({state['percent']}%). "
                        f"Check it with plugin_job_status(\"{job_id}\").")
            return state["message"] or f"'{plugin_id}' finished."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"
