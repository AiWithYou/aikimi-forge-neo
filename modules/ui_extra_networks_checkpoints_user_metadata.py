import json
import os.path
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path
from threading import RLock

import gradio as gr

from modules import images, sd_models, ui_extra_networks, ui_extra_networks_user_metadata
from modules.ui_components import ToolButton
from modules_forge import main_entry, presets

refresh_symbol = '\U0001f504'  # 🔄


_save_lock = RLock()


def metadata_version(filename):
    try:
        stat = os.stat(os.path.splitext(filename)[0] + ".json")
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _save_version(path):
    from modules.file_identity import cache_file_identity

    try:
        stamp = cache_file_identity(path, require_regular=True)
    except FileNotFoundError:
        return None
    if stamp[-1] is None:
        raise gr.Error("Cannot verify the checkpoint metadata. Reopen the editor.")
    return stamp


def read_checkpoint_metadata(filename):
    # Missing notes are normal. An unreadable sidecar must not turn into an empty edit.
    try:
        with open(os.path.splitext(filename)[0] + ".json", encoding="utf-8") as file:
            metadata = json.load(file)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise gr.Error("Cannot read checkpoint metadata.") from exc
    if not isinstance(metadata, dict):
        raise gr.Error("Invalid checkpoint metadata.")
    return metadata


def _check_temporary(temporary, stamp):
    current = temporary.lstat()
    if not stamp.st_ino or not os.path.samestat(stamp, current) or (current.st_size, current.st_mtime_ns) != (stamp.st_size, stamp.st_mtime_ns):
        raise gr.Error("The pending checkpoint file changed. Please save again.")


def _prepare_replacement(temporary, destination):
    try:
        mode = destination.lstat().st_mode
    except FileNotFoundError:
        # On Windows rename refuses to overwrite a file created in the meantime.
        return os.rename
    if os.name != "nt":
        os.chmod(temporary, mode & 0o777)
        return os.replace

    # os.replace alone gives an existing file the directory's default DACL.
    import ctypes

    api = ctypes.WinDLL("advapi32", use_last_error=True)
    dacl = 0x0004  # DACL_SECURITY_INFORMATION
    inherit = 0x0100  # SE_DACL_AUTO_INHERIT_REQ
    size = ctypes.c_ulong()
    api.GetFileSecurityW(str(destination), dacl, None, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    sd = ctypes.create_string_buffer(size.value)
    if not (
        api.GetFileSecurityW(str(destination), dacl, sd, size, ctypes.byref(size))
        and api.SetSecurityDescriptorControl(sd, inherit, inherit)
        and api.SetFileSecurityW(str(temporary), dacl, sd)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return os.replace


def _module_choices(modules):
    choices = sorted(((label, key) for key, (label, _) in modules.items()), key=lambda item: item[0].casefold())
    return [("Built in", "Built in"), *choices]


def _module_update(values):
    if isinstance(values, str):
        values = [values]
    modules, selected, missing = main_entry.checkpoint_module_snapshot(values or ())
    choices = _module_choices(modules)
    choices.extend((label, key) for key, label in missing.items())
    return gr.update(choices=choices, value=selected if values is not None else None)


def _refresh_modules(generation):
    main_entry.refresh_module_registry()
    modules, _, _ = main_entry.checkpoint_module_snapshot()
    return {"generation": generation, "choices": _module_choices(modules)}


def _selected_paths(values):
    if isinstance(values, str):
        values = [values]
    if values is not None and (not isinstance(values, list) or not all(isinstance(key, str) for key in values)):
        raise gr.Error("Invalid module selection.")
    if not values or values == ["Built in"]:
        return values
    if "Built in" in values:
        raise gr.Error("Select Built in alone or remove it before choosing additional modules.")
    modules, _, _ = main_entry.checkpoint_module_snapshot()
    if any(key not in modules or not os.path.isfile(modules[key][1]) for key in dict.fromkeys(values)):
        raise gr.Error("A selected VAE or text encoder is unavailable. Refresh the list and reselect it.")
    return sorted({modules[key][1] for key in values}, key=os.path.normcase)


class CheckpointUserMetadataEditor(ui_extra_networks_user_metadata.UserMetadataEditor):
    def __init__(self, ui, tabname, page):
        super().__init__(ui, tabname, page)

        self.select_vae = None
        self.sd_version = 'Unknown'

    def _target(self, name, path, loaded_id=..., *, preview=False, check_folder=False):
        from modules.file_identity import cache_file_identity

        # The browser identifies the displayed row. Only the current registered item supplies paths.
        item = self.page.items.get(name) if isinstance(name, str) else None
        filename = item and item.get("filename")
        stale = "The checkpoint changed or is unavailable. Refresh the list and reopen the editor."
        if not filename or filename != path or not os.path.isabs(filename):
            raise gr.Error(stale)
        model = Path(filename)
        if model.stem != name:
            raise gr.Error(stale)

        # page.items collapses equal stems, including .ckpt and .safetensors sharing a sidecar.
        registered = None
        ambiguous = "Multiple checkpoints share the same metadata and preview. Use separate names or folders."
        folded = name.casefold()
        alternate = folded.removesuffix(".preview") if preview and folded.endswith(".preview") else None

        def shares_output(other):
            candidate = other.casefold()
            if candidate == alternate:
                other += ".preview"
            elif candidate != folded:
                return False
            if name == other:
                return True
            # normcase cannot tell whether this particular directory ignores case.
            try:
                return model.samefile(model.with_name(other + model.suffix))
            except FileNotFoundError:
                return False

        try:
            for checkpoint in sd_models.checkpoints_list.values():
                other = checkpoint.filename
                if other == filename:
                    registered = other
                elif shares_output(os.path.splitext(os.path.basename(other))[0]):
                    if Path(other).parent.resolve() == model.parent.resolve():
                        raise gr.Error(ambiguous)
            if not registered:
                raise gr.Error(stale)
            if check_folder:
                # A sibling may have appeared since the last scan, even while preparing the write.
                with os.scandir(model.parent) as entries:
                    for entry in entries:
                        other, ext = os.path.splitext(entry.name)
                        if ext.lower() not in (".ckpt", ".safetensors", ".gguf") or not shares_output(other):
                            continue
                        if entry.name.endswith((".vae.ckpt", ".vae.safetensors")) or os.path.normcase(entry.name) == os.path.normcase(model.name):
                            continue
                        if entry.is_file():
                            raise gr.Error(ambiguous)
            stamp = cache_file_identity(filename, require_regular=True)
            if stamp[-1] is None:
                raise gr.Error(stale)
            parent = model.parent.stat()
        except OSError as exc:
            raise gr.Error(stale) from exc
        if not parent.st_ino or self.page.items.get(name) is not item or item.get("filename") != filename:
            raise gr.Error(stale)
        # Two folders can share a hard-linked model but have separate metadata and previews.
        identity = json.dumps([filename, item.get("local_preview"), stamp, parent.st_dev, parent.st_ino])
        if loaded_id is not ... and identity != loaded_id:
            raise gr.Error(stale)
        return item, identity, registered

    def _check_output(self, name, path, loaded_id, expected, destination, *, preview=False, final=True):
        if expected.is_symlink() or expected.resolve() != Path(destination):
            raise gr.Error("The checkpoint output path changed or is a symbolic link.")
        registry = sd_models.checkpoints_list
        self._target(name, path, loaded_id, preview=preview, check_folder=final)
        return registry

    def _write_output(self, name, item, check, destination, write):
        registry = sd_models.checkpoints_list
        for attempt in range(2):
            if check(destination, final=False) is not registry:
                raise gr.Error("The checkpoint list changed. Reopen the editor.")
            original = None
            try:
                with tempfile.NamedTemporaryFile(mode="wb", prefix=".aikimi-", suffix=destination.suffix, dir=destination.parent, delete=False) as file:
                    temporary = Path(file.name)
                    original = os.fstat(file.fileno())
                    if os.name == "nt":
                        # Copy the existing DACL before writing any bytes. Refresh it at publication.
                        _prepare_replacement(temporary, destination)
                    write(file)
                    file.flush()
                    stamp = os.fstat(file.fileno())
                busy = _save_lock
                if _save_lock.acquire(blocking=False):
                    try:
                        if self._replace(name, item, check, temporary, destination, stamp, registry):
                            original = None
                            return
                    finally:
                        _save_lock.release()
                    busy = sd_models._checkpoint_lock
                if attempt:
                    raise gr.Error("The checkpoint is busy. Reopen the editor.")
                _check_temporary(temporary, stamp)
            finally:
                # A moved directory can leave an unrelated file at the old path.
                if original is not None and original.st_ino:
                    with suppress(FileNotFoundError):
                        if os.path.samestat(original, temporary.lstat()):
                            temporary.unlink()
            # Discard the staged edit before waiting, then write the submitted data again.
            with busy:
                pass

    def _replace(self, name, item, check, temporary, destination, stamp, registry):
        lock = sd_models._checkpoint_lock
        filename, preview = item.get("filename"), item.get("local_preview")
        if check(destination) is not registry:
            raise gr.Error("The checkpoint list changed. Reopen the editor.")
        _check_temporary(temporary, stamp)
        replace = _prepare_replacement(temporary, destination)
        _check_temporary(temporary, stamp)
        if not lock.acquire(blocking=False):
            return False
        try:
            if (
                registry is not sd_models.checkpoints_list or self.page.items.get(name) is not item
                or item.get("filename") != filename or item.get("local_preview") != preview
            ):
                raise gr.Error("The checkpoint list changed. Reopen the editor.")
            replace(temporary, destination)
            item["_checkpoint_edit"] = object()
            if destination.suffix != ".json":
                # The preview is not visible to a card until the directory cache is updated.
                item["_checkpoint_previews"] = item.get("_checkpoint_previews", 0) + 1
            return True
        finally:
            lock.release()

    def write_user_metadata(self, name, edits, *, filename, item, check):
        expected = Path(filename).with_suffix(".json")
        output = expected.parent.resolve() / expected.name
        if not ui_extra_networks.path_is_parent(expected.parent, output):
            raise gr.Error("The checkpoint folder changed. Reopen the editor.")

        source = version = None

        def check_json(destination, *, final=True):
            nonlocal source, version
            registry = check(destination, final=final)
            current = _save_version(destination)
            if source is None:
                # Read once after the output check. A retry must still describe this same file.
                version = current
                source = read_checkpoint_metadata(destination)
            elif current != version:
                raise gr.Error("The checkpoint metadata changed. Reopen the editor.")
            return registry

        def write(file):
            file.write(json.dumps(source | edits, indent=4, ensure_ascii=False).encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())

        self._write_output(name, item, check_json, output, write)
        try:
            self.page.lister.update_file_entry(str(expected))
        except OSError:
            self.page.lister.reset()
            gr.Warning("The notes were saved, but the checkpoint list needs refreshing.")
        return source

    def save_user_metadata(self, name, desc, notes, vae, sd_version, path, loaded_id):
        if not all(isinstance(value, str) for value in (name, desc, notes)) or sd_version not in ("Unknown", *presets.PresetArch.choices()):
            raise gr.Error("Invalid checkpoint metadata.")
        paths = _selected_paths(vae)
        with _save_lock:
            item, _, filename = self._target(name, path, loaded_id)
            metadata = item.get("user_metadata")
            if metadata is not None and not isinstance(metadata, dict):
                raise gr.Error("Invalid checkpoint metadata.")
            edits = dict(description=desc, notes=notes, vae_te=paths, sd_arch=sd_version)

            def check(destination, *, final=True):
                return self._check_output(name, path, loaded_id, Path(filename).with_suffix(".json"), destination, final=final)

            source = self.write_user_metadata(name, edits, filename=filename, item=item, check=check)
            if metadata == source:
                metadata.update(edits)
            else:
                item["user_metadata"] = source | edits
            if "sd_version_str" not in source:
                item.pop("sd_version_str", None)

    def save_preview(self, index, gallery, name, path, loaded_id):
        item, _, filename = self._target(name, path, loaded_id, preview=True)
        preview = item.get("local_preview") or ""
        base, extension = os.path.splitext(preview)
        if base != os.path.splitext(filename)[0] or extension[1:].lower() not in ui_extra_networks.allowed_preview_extensions():
            raise gr.Error("Invalid checkpoint preview path.")
        model = Path(filename)
        output = model.parent.resolve() / model.with_suffix(extension).name

        def check(destination, *, final=True):
            if output != Path(destination) or not any(
                ui_extra_networks.path_is_parent(directory, output) for directory in self.page.allowed_directories_for_previews()
            ):
                raise gr.Error("The preview folder changed. Reopen the editor.")
            return self._check_output(name, path, loaded_id, Path(preview), output, preview=True, final=final)

        replaced = False

        def write_image(image, geninfo, destination):
            nonlocal replaced
            if Path(destination) != output:
                raise gr.Error("The checkpoint preview changed. Reopen the editor.")

            def write(file):
                images.save_image_with_geninfo(image, geninfo, file, extension)

            self._write_output(name, item, check, output, write)
            replaced = True

        try:
            return super().save_preview(index, gallery, name, item=item, write_image=write_image)
        except Exception:
            if replaced:
                self.page.lister.reset()
                item["preview"] = None
            raise
        finally:
            if replaced:
                with sd_models._checkpoint_lock:
                    item["_checkpoint_previews"] -= 1
                    item["_checkpoint_edit"] = object()

    def setup_ui(self, gallery):
        super().setup_ui(gallery, extra_inputs=[self.edit_path, self.loaded_id], refresh_on_success_only=True)

    def put_values_into_components(self, name, path):
        item, identity, filename = self._target(name, path)
        edit = item.get("_checkpoint_edit")
        stamp = metadata_version(filename)
        user_metadata = read_checkpoint_metadata(filename)
        snapshot = dict(item, user_metadata=user_metadata)
        if not user_metadata:
            snapshot["description"] = self.page.find_description(os.path.splitext(filename)[0]) or ""
        values = super().put_values_into_components(name, item=snapshot)

        vae = user_metadata.get('vae_te', None)
        if vae is None:     # fallback to old type
            vae = user_metadata.get('vae', None)
        vae = _module_update(vae)

        version = user_metadata.get("sd_arch", "Unknown")
        self._target(name, path, identity)
        if metadata_version(filename) != stamp:
            raise gr.Error("The checkpoint metadata changed. Reopen the editor.")
        with _save_lock:
            if self.page.items.get(name) is not item or item.get("_checkpoint_edit") is not edit:
                raise gr.Error("The checkpoint changed. Reopen the editor.")

        return [
            *values[0:5],
            vae,
            version,
            identity,
            uuid.uuid4().hex,
        ]

    def create_editor(self):
        self.create_default_editor_elems()
        self.edit_path = gr.Textbox(visible=False, elem_id=f"{self.id_part}_path")
        # Capture this ID with the browser's form values, even if a later open finishes while queued.
        self.loaded_id = gr.Textbox(visible=False)
        self.edit_path.do_not_save_to_config = self.loaded_id.do_not_save_to_config = True
        self.edit_generation = gr.Textbox(visible=False)
        self.refresh_result = gr.JSON(visible=False)
        self.edit_generation.do_not_save_to_config = self.refresh_result.do_not_save_to_config = True

        self.sd_version = gr.Radio(["Unknown", *presets.PresetArch.choices()], value='Unknown', label='Base model', interactive=True)

        with gr.Row():
            self.select_vae = gr.Dropdown(choices=[], value=None, label="Preferred VAE / Text encoder(s)", elem_id="checpoint_edit_user_metadata_preferred_vae", multiselect=True)
            self.select_vae.do_not_save_to_config = True
            self.refresh = ToolButton(refresh_symbol)

            scan = self.refresh.click(fn=_refresh_modules, inputs=[self.edit_generation], outputs=[self.refresh_result], show_progress="hidden")
            # Merge with live browser selections only when the response reaches the same opening.
            scan.success(
                fn=None,
                js="checkpointModuleChoices",
                inputs=[self.refresh_result, self.edit_generation, self.select_vae],
                outputs=[self.select_vae],
            )

        self.edit_notes = gr.TextArea(label='Notes', lines=4)

        self.create_default_buttons()

        viewed_components = [
            self.edit_name,
            self.edit_description,
            self.html_filedata,
            self.html_preview,
            self.edit_notes,
            self.select_vae,
            self.sd_version,
            self.loaded_id,
            self.edit_generation,
        ]

        edit = self.button_edit.click(
            fn=self.put_values_into_components,
            inputs=[self.edit_name_input, self.edit_path],
            outputs=viewed_components,
        )
        edit.then(fn=lambda: gr.update(visible=True), inputs=[], outputs=[self.box])

        edited_components = [
            self.edit_description,
            self.edit_notes,
            self.select_vae,
            self.sd_version,
            self.edit_path,
            self.loaded_id,
        ]

        # The client can show newly scanned IDs before Gradio knows them. Validate against the live registry on save.
        self.setup_save_handler(self.button_save, self.save_user_metadata, edited_components, close_on_success_only=True, preprocess=False)
