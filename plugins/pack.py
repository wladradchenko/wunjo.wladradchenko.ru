#!/usr/bin/env python3
"""Validate and pack Wunjo Make plugins into ``.wmplugin`` archives.

Usage:
    python pack.py <plugin-dir> [<plugin-dir> ...]   # validate + pack each
    python pack.py --all                             # pack every plugin here
    python pack.py --check <plugin-dir>              # validate only, do not pack
    python pack.py --debug <plugin-dir>              # the plugin's debug build

A plugin may keep a ``debug.json`` next to its manifest: keys that replace the
manifest's own in a build meant for its author only — the address of a test
server, say, that users must not see. ``--debug`` packs that build as
``<id>-<version>-debug.wmplugin``; ``debug.json`` itself is never packed.

An archive is a plain ZIP whose root is the plugin folder's contents. Model
weights (``models/``) and any environment (``venv*``, ``__pycache__``) are never
packed — they are fetched or built on the user's machine at install time.

The validation rules here are the source of truth for the format; the desktop
importer applies the same checks before it will enable an "Import" button.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

MANIFEST = "plugin.json"
DEBUG_OVERLAY = "debug.json"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
KINDS = {"api", "local"}
# Private only. Installing into the application's own venv used to be allowed
# and bought nothing but coupling: whichever plugin pinned hardest decided for
# the rest. uv builds a private environment from cache fast enough that there
# is no reason to share one.
VENVS = {"private"}
TARGETS = {"video", "audio", "face", "generator", "prompt", "agent"}
# What a downloaded weight may be wrapped in. Runtimes ship as release archives
# — tarballs on Linux, zips on Windows — so a weight is not always one file.
UNPACK_KINDS = {"zip", "tar.gz"}
RESULT_TYPES = {"video", "audio", "image", "subtitle", "none"}
RESULT_PLACES = {"bin", "timeline", "replace-zone", "none"}
KNOWN_OS = {"linux", "windows", "macos"}
VERSION_RE = re.compile(r"^\d+(\.\d+)*$")


def version_tuple(value):
    """Dotted version as a comparable tuple; "3.1" and "3.1.0" compare equal."""
    parts = [int(part) for part in value.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)
# Anywhere in the tree: build leftovers, never part of a plugin.
EXCLUDE_DIRS = {"__pycache__", ".git"}
# Only at the plugin's own root. "models" there is the weights folder, fetched on
# the user's machine; deeper down it is ordinary source — LatentSync keeps its
# UNet in latentsync/models/, and dropping that shipped an archive that imported
# nothing and failed only at render time.
EXCLUDE_ROOT_DIRS = {"models"}
EXCLUDE_PREFIX = ("venv",)


def _local_name(tag):
    """Strip the XML namespace an effect file declares (xmlns=…/wunjo.online)."""
    return tag.rsplit("}", 1)[-1]


def validate_effects(plugin_dir, manifest, errors):
    """Check the effect XMLs a plugin brings along (manifest field ``effects``).

    Installing the plugin drops these into the editor's effects folder and
    uninstalling takes them away, so they must be readable and must not be able
    to shadow a built-in effect — hence the id rule.
    """
    plugin_id = manifest.get("id") or ""
    entries = manifest.get("effects", []) or []
    if not isinstance(entries, list):
        errors.append("'effects' must be a list of paths")
        return
    root = os.path.abspath(plugin_dir)
    shipped = {}
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            errors.append("every 'effects' entry must be the path of an effect XML")
            continue
        path = os.path.abspath(os.path.join(root, entry))
        if os.path.commonpath([root, path]) != root:
            errors.append("effect '%s' must live inside the plugin folder" % entry)
            continue
        if not os.path.isfile(path):
            errors.append("effect '%s' was not found" % entry)
            continue
        try:
            base = ET.parse(path).getroot()
        except ET.ParseError as error:
            errors.append("effect '%s' is not valid XML: %s" % (entry, error))
            continue
        if _local_name(base.tag) != "effect":
            errors.append("effect '%s' must have a single <effect> root" % entry)
            continue
        if not base.get("tag"):
            errors.append("effect '%s' does not name the MLT service it is built on" % entry)
        effect_id = base.get("id")
        if not effect_id:
            errors.append("effect '%s' has no id" % entry)
            continue
        if plugin_id and effect_id != plugin_id and not effect_id.startswith(plugin_id + "."):
            errors.append("effect id '%s' must be '%s' or start with '%s.'"
                          % (effect_id, plugin_id, plugin_id))
        shipped[effect_id] = base.get("wunjo_requires")

    for effect_id, requires in shipped.items():
        if requires and requires not in shipped:
            errors.append("effect '%s' requires '%s', which this plugin does not ship"
                          % (effect_id, requires))


# The app's own skills and loops. A plugin document of the same name would never
# be read (the built-in wins), so packing one is refused rather than shipped dead.
BUILTIN_GUIDANCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "portable", "data", "guidance")
GUIDANCE_KINDS = (("skills", 450), ("loops", 700))  # README's upper word counts


def _front_matter(text):
    """The `name:` / `description:` header a guidance document opens with."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            meta = {}
            for line in lines[1:index]:
                key, separator, value = line.partition(":")
                if separator:
                    meta[key.strip().lower()] = value.strip()
            return meta
    return None


def validate_guidance(plugin_dir, manifest, errors):
    """Check the skills and loops a plugin brings to the assistant (``guidance``).

    While the plugin is installed they appear in the chat's library next to the
    built-in ones, so each needs the same header and must not collide with a
    built-in name. Length is only warned about: the README's limits are advice.
    """
    guidance = manifest.get("guidance")
    if guidance is None:
        return
    if not isinstance(guidance, dict) or not set(guidance) <= {"skills", "loops"}:
        errors.append("'guidance' must be an object with 'skills' and/or 'loops'")
        return
    root = os.path.abspath(plugin_dir)
    for kind, words in GUIDANCE_KINDS:
        entries = guidance.get(kind, []) or []
        if not isinstance(entries, list):
            errors.append("'guidance.%s' must be a list of paths" % kind)
            continue
        names = set()
        for entry in entries:
            if not isinstance(entry, str) or not entry.endswith(".md"):
                errors.append("every 'guidance.%s' entry must be the path of a .md file" % kind)
                continue
            path = os.path.abspath(os.path.join(root, entry))
            if os.path.commonpath([root, path]) != root:
                errors.append("guidance '%s' must live inside the plugin folder" % entry)
                continue
            if not os.path.isfile(path):
                errors.append("guidance '%s' was not found" % entry)
                continue
            name = os.path.basename(entry)[:-3]
            if not name or name.startswith("."):
                errors.append("guidance '%s' needs a file name" % entry)
                continue
            if name in names:
                errors.append("guidance.%s names '%s' twice" % (kind, name))
            names.add(name)
            if os.path.isfile(os.path.join(BUILTIN_GUIDANCE, kind, name + ".md")):
                errors.append("guidance '%s' has the name of a built-in %s and would never be read" % (entry, kind[:-1]))
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
            meta = _front_matter(text)
            if meta is None or meta.get("name") != name or not meta.get("description"):
                errors.append("guidance '%s' must open with a header giving name: %s and a description" % (entry, name))
            count = len(text.split())
            if count > words + 50:
                print("  WARNING: guidance '%s' is %d words; the README asks for at most %d" % (entry, count, words),
                      file=sys.stderr)


def validate(plugin_dir):
    """Return (manifest_dict, errors_list). manifest is None if unreadable."""
    errors = []
    manifest_path = os.path.join(plugin_dir, MANIFEST)
    if not os.path.isfile(manifest_path):
        return None, ["%s is missing" % MANIFEST]
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except ValueError as error:
        return None, ["%s is not valid JSON: %s" % (MANIFEST, error)]

    def require(field):
        if field not in manifest or manifest[field] in (None, ""):
            errors.append("missing required field '%s'" % field)
            return False
        return True

    if manifest.get("manifest_version") != 1:
        errors.append("manifest_version must be 1")

    folder = os.path.basename(os.path.normpath(plugin_dir))
    if require("id"):
        plugin_id = manifest["id"]
        if not ID_RE.match(plugin_id):
            errors.append("id '%s' must match %s" % (plugin_id, ID_RE.pattern))
        elif plugin_id != folder:
            errors.append("id '%s' must equal the folder name '%s'" % (plugin_id, folder))

    require("name")
    require("version")

    if require("kind") and manifest["kind"] not in KINDS:
        errors.append("kind must be one of %s" % sorted(KINDS))

    venv = manifest.get("venv", "private")
    if venv not in VENVS:
        errors.append("venv must be one of %s" % sorted(VENVS))

    # "target" is one kind of clip, or a list of them for a plugin that works on
    # more than one — finding shot changes and speaker turns is one job with two
    # halves, and it belongs on video and on audio alike.
    wanted = []
    if require("target"):
        wanted = manifest["target"]
        wanted = wanted if isinstance(wanted, list) else [wanted]
        if not wanted:
            errors.append("'target' must name at least one kind of clip")
        for entry in wanted:
            if entry not in TARGETS:
                errors.append("target must be one of %s" % sorted(TARGETS))
                break
        # An agent drives the whole editor from the chat and has no clip to work
        # on; pairing it with a clip target would put it in menus where nothing
        # it does makes sense.
        if "agent" in wanted and len(wanted) > 1:
            errors.append("target 'agent' cannot be combined with another target")

    if "scene3d" in manifest:
        scene = manifest["scene3d"]
        extensions = scene.get("extensions") if isinstance(scene, dict) else None
        if (manifest.get("kind") != "local" or "agent" in wanted
                or not isinstance(extensions, list) or not extensions
                or any(not isinstance(ext, str) or not re.fullmatch("[a-z0-9]{1,24}", ext)
                       or ext == "glb" for ext in extensions)
                or any(key in scene and not isinstance(scene[key], bool) for key in ("import", "open", "receive_glb"))):
            errors.append("invalid local scene3d provider or file extensions")

    # Weights may come in variants — one per platform, per GPU backend, per
    # amount of video memory — and the editor picks the one this machine can run.
    for model in manifest.get("models", []) or []:
        if not isinstance(model, dict):
            errors.append("every 'models' entry must be an object")
            continue
        unpack = model.get("unpack")
        if unpack is not None and unpack not in UNPACK_KINDS:
            errors.append("model '%s': unpack must be one of %s" % (model.get("name", "?"), sorted(UNPACK_KINDS)))
        low, high = model.get("min_vram_gb"), model.get("max_vram_gb")
        if low is not None and high is not None and low >= high:
            errors.append("model '%s': min_vram_gb must be below max_vram_gb" % model.get("name", "?"))

    # Sizes of one model the user chooses between: each names what it asks of
    # the machine, and every weight that names a size must name a declared one.
    variant_ids = set()
    for variant in manifest.get("variants", []) or []:
        if not isinstance(variant, dict) or not variant.get("id"):
            errors.append("every 'variants' entry must be an object with an 'id'")
            continue
        if variant["id"] in variant_ids:
            errors.append("variant '%s' is declared twice" % variant["id"])
        variant_ids.add(variant["id"])
        if "min_vram_gb" in variant and not isinstance(variant["min_vram_gb"], (int, float)):
            errors.append("variant '%s': min_vram_gb must be a number" % variant["id"])
        if "cpu_ok" in variant and not isinstance(variant["cpu_ok"], bool):
            errors.append("variant '%s': cpu_ok must be true or false" % variant["id"])
    targets = manifest.get("target") if isinstance(manifest.get("target"), list) else [manifest.get("target")]
    prompts = manifest.get("prompts", [])
    if not isinstance(prompts, list):
        errors.append("'prompts' must be a list")
        prompts = []
    if "prompt" in targets and not prompts:
        errors.append("a prompt plugin needs at least one command in 'prompts'")
    if prompts and "prompt" not in targets:
        errors.append("'prompts' requires the 'prompt' target")
    prompt_ids = set()
    for command in prompts:
        if not isinstance(command, dict) or not isinstance(command.get("id"), str) or not re.fullmatch(
                r"[a-z0-9][a-z0-9-]*", command["id"]):
            errors.append("every prompt needs an id of lowercase letters, digits and dashes")
            continue
        key = command["id"]
        if key in prompt_ids:
            errors.append("prompt '%s' is declared twice" % key)
        prompt_ids.add(key)
        for field in ("title", "text"):
            if not isinstance(command.get(field), str) or not command[field].strip():
                errors.append("prompt '%s' needs a non-empty '%s'" % (key, field))

    # A generator is run from a card in the chat, and the card is its form. A
    # plugin that makes several things brings a card for each, like effects.
    generate = manifest.get("generate")
    if generate is not None and not isinstance(generate, list):
        errors.append("'generate' must be a list of cards: [{\"id\", \"title\", \"fields\"}]")
        generate = []
    if "generator" in targets and not generate:
        errors.append("a generator needs at least one card in 'generate'")
    field_types = {"text", "string", "enum", "set", "number", "bool", "media", "media_list"}
    card_ids = set()
    for card in generate or []:
        if not isinstance(card, dict) or not re.match(r"^[a-z0-9][a-z0-9-]*$", str(card.get("id", ""))):
            errors.append("every 'generate' card needs an 'id' of lowercase letters, digits and dashes")
            continue
        cid = card["id"]
        if cid in card_ids:
            errors.append("the 'generate' card '%s' is declared twice" % cid)
        card_ids.add(cid)
        if not card.get("fields"):
            errors.append("the 'generate' card '%s' has no fields" % cid)
        keys = [f.get("key") for f in card.get("fields", []) if isinstance(f, dict)]
        for field in card.get("fields", []):
            if not isinstance(field, dict) or not field.get("key"):
                errors.append("card '%s': every field needs a 'key'" % cid)
                continue
            if field.get("type", "string") not in field_types:
                errors.append("card '%s', field '%s': type must be one of %s" % (cid, field["key"], ", ".join(sorted(field_types))))
            if field.get("type") == "enum" and field.get("labels") and len(field["labels"]) != len(field.get("options", [])):
                errors.append("card '%s', field '%s': 'labels' must name every option" % (cid, field["key"]))
            if "show_if" in field and "hide_if" in field:
                errors.append("card '%s', field '%s': choose either 'show_if' or 'hide_if'" % (cid, field["key"]))
            for condition in ("show_if", "hide_if"):
                rule = field.get(condition)
                if rule is not None and (not isinstance(rule, dict) or len(rule) != 1 or next(iter(rule)) not in keys):
                    errors.append("card '%s', field '%s': '%s' must name one other field" % (cid, field["key"], condition))
            if field.get("type") == "media" and field.get("accept", "image") not in ("image", "video"):
                errors.append("card '%s', field '%s': 'accept' must be image or video" % (cid, field["key"]))
            if field.get("type") == "media_list":
                items = field.get("items")
                if not isinstance(items, list) or not items or not all(
                        isinstance(i, dict) and re.match(r"^[a-z][a-z0-9]*$", str(i.get("key", ""))) and i.get("accept", "image") in ("image", "video", "audio")
                        and isinstance(i.get("max", 1), int) and i.get("max", 1) >= 1 for i in items):
                    errors.append("card '%s', field '%s': 'items' must list {key, accept: image|video|audio, max}" % (cid, field["key"]))
                for item in items if isinstance(items, list) else []:
                    max_by = item.get("max_by") if isinstance(item, dict) else None
                    if max_by is None:
                        continue
                    top = item.get("max", 1)
                    table = next(iter(max_by.values())) if isinstance(max_by, dict) and len(max_by) == 1 else None
                    if (table is None or next(iter(max_by)) not in keys or next(iter(max_by)) == field["key"]
                            or not isinstance(table, dict) or not all(isinstance(n, int) and 0 <= n <= top for n in table.values())):
                        errors.append("card '%s', field '%s': 'max_by' must name one other field and give whole numbers from 0 to 'max'"
                                      % (cid, field["key"]))
            if field.get("type") == "number" and ("min" in field or "max" in field):
                low, high = field.get("min"), field.get("max")
                if not isinstance(low, (int, float)) or not isinstance(high, (int, float)) or low >= high:
                    errors.append("card '%s', field '%s': 'min' must be below 'max'" % (cid, field["key"]))
        for action in card.get("actions", []) or []:
            if not isinstance(action, dict) or not re.match(r"^[a-z0-9][a-z0-9-]*$", str(action.get("id", ""))) or action.get("id") == "generate":
                errors.append("card '%s': every action needs an 'id' of lowercase letters, digits and dashes, other than 'generate'" % cid)
    for model in manifest.get("models", []) or []:
        if isinstance(model, dict) and model.get("variant") and model["variant"] not in variant_ids:
            errors.append("model '%s' names the variant '%s', which is not declared" % (model.get("name", "?"), model["variant"]))

    # An icon is optional, but a named one that is not there would silently
    # fall back to the generic wand and leave the author wondering why.
    icon = manifest.get("icon")
    if icon:
        if not isinstance(icon, str) or not os.path.isfile(os.path.join(plugin_dir, icon)):
            errors.append("icon '%s' was not found" % icon)
        elif not icon.lower().endswith(".svg"):
            errors.append("icon '%s' should be an SVG so it follows the theme" % icon)

    if require("entry"):
        if not os.path.isfile(os.path.join(plugin_dir, manifest["entry"])):
            errors.append("entry script '%s' not found" % manifest["entry"])

    library = manifest.get("library")
    if library is not None:
        # the plugin's own files in its cloud, listed on the Online Resources tab
        path = os.path.join(plugin_dir, library) if isinstance(library, str) else ""
        if not path or not os.path.isfile(path):
            errors.append("library file '%s' not found" % library)
        else:
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    described = json.load(handle)
            except ValueError as error:
                errors.append("library file '%s' is not valid JSON: %s" % (library, error))
            else:
                search = ((described.get("api") or {}).get("search") or {}) if isinstance(described, dict) else {}
                if not isinstance(described, dict) or not described.get("name") or not (search.get("req") or {}).get("path"):
                    errors.append("library file '%s' needs 'name' and 'api.search.req.path'" % library)

    if manifest.get("kind") == "api":
        provider = manifest.get("provider")
        if not isinstance(provider, dict) or not provider.get("name"):
            errors.append("kind 'api' requires provider.name")

    for key in ("input", "result"):
        if key in manifest and not isinstance(manifest[key], dict):
            errors.append("'%s' must be an object" % key)
    result = manifest.get("result", {})
    if isinstance(result, dict):
        if result.get("type", "none") not in RESULT_TYPES:
            errors.append("result.type must be one of %s" % sorted(RESULT_TYPES))
        if result.get("place", "none") not in RESULT_PLACES:
            errors.append("result.place must be one of %s" % sorted(RESULT_PLACES))

    for entry in manifest.get("os", []) or []:
        if entry not in KNOWN_OS:
            errors.append("unknown os '%s'" % entry)

    # The editor version this plugin was built against. Optional, but a typo
    # that parses as 0 would silently block every release, so it is checked.
    bounds = {}
    for field in ("min_app_version", "max_app_version"):
        value = manifest.get(field) or ""
        if not value:
            continue
        if not VERSION_RE.match(value):
            errors.append("'%s' must look like \"3\", \"3.1\" or \"3.1.2\", not '%s'" % (field, value))
        else:
            bounds[field] = version_tuple(value)
    if "min_app_version" in bounds and "max_app_version" in bounds:
        if bounds["min_app_version"] > bounds["max_app_version"]:
            errors.append("'min_app_version' (%s) is newer than 'max_app_version' (%s)"
                          % (manifest["min_app_version"], manifest["max_app_version"]))

    # GPU variants of the requirements: the plugin pins what it works with per
    # CUDA line, the editor picks by the driver it finds.
    variants = manifest.get("requirements_cuda", []) or []
    if not isinstance(variants, list):
        errors.append("'requirements_cuda' must be a list")
        variants = []
    for variant in variants:
        if not isinstance(variant, dict) or not variant.get("file"):
            errors.append("every 'requirements_cuda' entry needs a 'file'")
            continue
        if not os.path.isfile(os.path.join(plugin_dir, variant["file"])):
            errors.append("requirements file '%s' not found" % variant["file"])
        if not isinstance(variant.get("min_driver_cuda", 0), (int, float)):
            errors.append("'min_driver_cuda' of '%s' must be a number" % variant["file"])

    # How the preset panel reads for this plugin (all fields optional).
    sets_ui = manifest.get("sets", {}) or {}
    if not isinstance(sets_ui, dict):
        errors.append("'sets' must be an object")
    else:
        for field in ("label", "action", "filter", "detail"):
            if field in sets_ui and not isinstance(sets_ui[field], str):
                errors.append("'sets.%s' must be a string" % field)

    validate_effects(plugin_dir, manifest, errors)
    validate_guidance(plugin_dir, manifest, errors)

    return manifest, errors


def _packable(root, names, plugin_dir, bundle_models=False):
    """Which subfolders go into the archive.

    ``models/`` at the plugin root is normally left out — weights are fetched on
    the user's machine, and nobody wants a five-gigabyte archive. A plugin whose
    models are small enough to carry says so with ``"bundle_models": true`` and
    ships them, so installing it is the whole of the setup.
    """
    at_root = os.path.abspath(root) == os.path.abspath(plugin_dir)
    excluded_here = set() if bundle_models else EXCLUDE_ROOT_DIRS
    names[:] = [
        n
        for n in names
        if n not in EXCLUDE_DIRS
        and not n.startswith(EXCLUDE_PREFIX)
        and not (at_root and n in excluded_here)
    ]
    return names


def pack(plugin_dir, out_dir, suffix=""):
    manifest, errors = validate(plugin_dir)
    if errors:
        for error in errors:
            print("  ERROR: %s" % error, file=sys.stderr)
        return None
    os.makedirs(out_dir, exist_ok=True)
    name = "%s-%s%s.wmplugin" % (manifest["id"], manifest["version"], suffix)
    archive = os.path.join(out_dir, name)
    bundle_models = bool(manifest.get("bundle_models"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(plugin_dir):
            _packable(root, dirs, plugin_dir, bundle_models)
            for filename in files:
                if filename.endswith((".pyc", ".pyo")):
                    continue
                if root == plugin_dir and filename == DEBUG_OVERLAY:
                    continue
                full = os.path.join(root, filename)
                rel = os.path.relpath(full, plugin_dir)
                zf.write(full, rel)
    return archive


def debug_copy(plugin_dir, scratch):
    """A copy of the plugin with debug.json laid over its manifest, or None."""
    overlay_path = os.path.join(plugin_dir, DEBUG_OVERLAY)
    if not os.path.isfile(overlay_path):
        print("%s: no %s" % (os.path.basename(os.path.normpath(plugin_dir)), DEBUG_OVERLAY))
        return None
    with open(os.path.join(plugin_dir, MANIFEST), encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(overlay_path, encoding="utf-8") as handle:
        manifest.update(json.load(handle))
    # validate() wants the folder named after the id
    copy = os.path.join(scratch, os.path.basename(os.path.normpath(plugin_dir)))
    shutil.copytree(plugin_dir, copy, ignore=shutil.ignore_patterns("venv*", "__pycache__", ".git", "models", DEBUG_OVERLAY))
    with open(os.path.join(copy, MANIFEST), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=4)
        handle.write("\n")
    return copy


def main():
    parser = argparse.ArgumentParser(description="Pack Wunjo Make plugins.")
    parser.add_argument("plugins", nargs="*", help="plugin folders")
    parser.add_argument("--all", action="store_true", help="pack every plugin folder here")
    parser.add_argument("--check", action="store_true", help="validate only, do not pack")
    parser.add_argument("--debug", action="store_true", help="pack the debug build (plugin.json with debug.json laid over it)")
    parser.add_argument("-o", "--out", default="dist", help="output directory (default: dist)")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.all:
        targets = [os.path.join(here, n) for n in sorted(os.listdir(here))
                   if os.path.isfile(os.path.join(here, n, MANIFEST))]
    else:
        targets = [os.path.abspath(p) for p in args.plugins]
    if not targets:
        parser.error("no plugin folders given (use folder names or --all)")

    scratch = tempfile.mkdtemp() if args.debug else None
    if scratch:
        targets = [t for t in (debug_copy(p, scratch) for p in targets) if t]
    failures = 0
    for plugin_dir in targets:
        label = os.path.basename(os.path.normpath(plugin_dir))
        manifest, errors = validate(plugin_dir)
        if errors:
            failures += 1
            print("%s: INVALID" % label)
            for error in errors:
                print("  - %s" % error)
            continue
        if args.check:
            print("%s: OK (%s %s, %s/%s)" % (label, manifest["name"], manifest["version"],
                                             manifest["kind"], manifest["target"]))
            continue
        archive = pack(plugin_dir, os.path.abspath(args.out), "-debug" if args.debug else "")
        if archive:
            print("%s -> %s (%d bytes)" % (label, archive, os.path.getsize(archive)))
        else:
            failures += 1
    if scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
