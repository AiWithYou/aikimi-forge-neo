import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext

import gradio as gr

from modules import (
    aikimi_diagnostics,
    cache,
    errors,
    script_callbacks,
    scripts,
    sd_models,
    shared,
    shared_items,
    sysinfo,
    timer,
    ui_common,
)
from modules.call_queue import wrap_gradio_call_no_job
from modules.options import OptionRow, options_section
from modules.shared import opts
from modules.ui_components import FormRow
from modules.ui_gradio_extensions import reload_javascript
from modules_forge import main_entry

CURRENT_ROW: gr.Row = None


def get_value_for_setting(key):
    value = getattr(opts, key)

    info = opts.data_labels[key]
    args = info.component_args() if callable(info.component_args) else info.component_args or {}
    args = {k: v for k, v in args.items() if k not in {"precision"}}

    return gr.update(value=value, **args)


def create_setting_component(key, is_quicksettings=False):
    def fun():
        return opts.data[key] if key in opts.data else opts.data_labels[key].default

    info = opts.data_labels[key]
    t = type(info.default)

    args = info.component_args() if callable(info.component_args) else info.component_args

    if info.component is not None:
        comp = info.component
    elif t is str:
        comp = gr.Textbox
    elif t is int:
        comp = gr.Number
    elif t is bool:
        comp = gr.Checkbox
    else:
        raise Exception(f"bad options item type: {t} for key {key}")

    elem_id = f"setting_{key}"

    if comp == gr.State:
        return gr.State(fun())
    elif isinstance(info, OptionRow) or comp == FormRow:
        global CURRENT_ROW

        if CURRENT_ROW is None:
            CURRENT_ROW = FormRow()
            CURRENT_ROW.__enter__()
        else:
            CURRENT_ROW.__exit__()
            CURRENT_ROW = None

        return gr.State(None)

    if info.refresh is not None:
        if is_quicksettings:
            res = comp(label=info.label, value=fun(), elem_id=elem_id, **(args or {}))
            ui_common.create_refresh_button(res, info.refresh, info.component_args, f"refresh_{key}")
        else:
            with FormRow():
                res = comp(label=info.label, value=fun(), elem_id=elem_id, **(args or {}))
                ui_common.create_refresh_button(res, info.refresh, info.component_args, f"refresh_{key}")
    else:
        res = comp(label=info.label, value=fun(), elem_id=elem_id, **(args or {}))

    return res


class UiSettings:
    submit = None
    result = None
    interface = None
    components = None
    component_dict = None
    dummy_component = None
    quicksettings_list = None
    quicksettings_names = None
    text_settings = None
    show_all_pages = None
    show_one_page = None
    search_input = None

    def run_settings(self, *args):
        changed = []

        if __debug__:
            for key, value, comp in zip(opts.data_labels.keys(), args, self.components, strict=False):
                if comp == self.dummy_component or opts.same_type(value, opts.data_labels[key].default):
                    continue
                expected = type(opts.data_labels[key].default).__name__
                raise AssertionError(f"Bad value for setting {key}: {value}; expecting {expected}")

        for key, value, comp in zip(opts.data_labels.keys(), args, self.components, strict=False):
            if comp == self.dummy_component:
                continue

            # managed by Forge, do not set
            if key in ("sd_model_checkpoint", "sd_vae"):
                continue

            if opts.set(key, value):
                changed.append(key)

        try:
            opts.save(shared.config_filename)
        except RuntimeError:
            return opts.dumpjson(), f'{len(changed)} settings changed without save: {", ".join(changed)}.'
        return opts.dumpjson(), f'{len(changed)} settings changed{": " if changed else ""}{", ".join(changed)}.'

    def run_settings_single(self, value, key):
        if not opts.same_type(value, opts.data_labels[key].default):
            return gr.update(visible=True), opts.dumpjson()

        if value is None or not opts.set(key, value):
            return gr.update(value=getattr(opts, key)), opts.dumpjson()

        opts.save(shared.config_filename)

        return get_value_for_setting(key), opts.dumpjson()

    def register_settings(self):
        script_callbacks.ui_settings_callback()

    def create_ui(self, loadsave, dummy_component):
        self.components = []
        self.component_dict = {}
        self.dummy_component = dummy_component

        shared.settings_components = self.component_dict

        # we add this as late as possible so that scripts have already registered their callbacks
        opts.data_labels.update(
            options_section(
                ("callbacks", "Callbacks", "system"),
                {**shared_items.callbacks_order_settings()},
            )
        )

        opts.reorder()

        with gr.Blocks(analytics_enabled=False) as settings_interface:
            with gr.Row():
                with gr.Column(scale=6):
                    self.submit = gr.Button(value="Apply settings", variant="primary", elem_id="settings_submit")
                with gr.Column():
                    restart_gradio = gr.Button(value="Reload UI", variant="primary", elem_id="settings_restart_gradio")

            self.result = gr.HTML(elem_id="settings_result")

            self.quicksettings_names = opts.quicksettings_list
            self.quicksettings_names = {x: i for i, x in enumerate(self.quicksettings_names) if x != "quicksettings"}

            self.quicksettings_list = []

            previous_section = None
            current_tab = None
            current_row = None
            with gr.Tabs(elem_id="settings"):
                for i, (k, item) in enumerate(opts.data_labels.items()):
                    section_must_be_skipped = item.section[0] is None

                    if previous_section != item.section and not section_must_be_skipped:
                        elem_id, text = item.section

                        if current_tab is not None:
                            current_row.__exit__()
                            current_tab.__exit__()

                        gr.Group()
                        current_tab = gr.TabItem(elem_id=f"settings_{elem_id}", label=text)
                        current_tab.__enter__()
                        current_row = gr.Column(elem_id=f"column_settings_{elem_id}", variant="compact")
                        current_row.__enter__()

                        previous_section = item.section

                    if k in self.quicksettings_names and not shared.cmd_opts.freeze_settings:
                        self.quicksettings_list.append((i, k, item))
                        self.components.append(dummy_component)
                    elif section_must_be_skipped:
                        self.components.append(dummy_component)
                    else:
                        component = create_setting_component(k)
                        self.component_dict[k] = component
                        self.components.append(component)

                if current_tab is not None:
                    current_row.__exit__()
                    current_tab.__exit__()

                with gr.TabItem("Defaults", id="defaults", elem_id="settings_tab_defaults"):
                    loadsave.create_ui()

                with gr.TabItem("Diagnostics", id="diagnostics", elem_id="settings_tab_diagnostics") as diagnostics_tab:
                    gr.Markdown(
                        "Review the local runtime, storage, security boundary, and built-in workflows. "
                        "This check does not download models, run generation, or recompute large model hashes."
                    )
                    diagnostics_refresh = gr.Button(
                        value="Run System Check",
                        variant="secondary",
                        elem_id="aikimi_diagnostics_refresh",
                    )
                    diagnostics_output = gr.HTML(
                        value='<p role="status">System check results will appear here.</p>',
                        elem_id="aikimi_system_check",
                    )

                with gr.TabItem("Sysinfo", id="sysinfo", elem_id="settings_tab_sysinfo"):
                    gr.HTML('<a href="./internal/sysinfo-download" class="sysinfo_big_link" download>Download system info</a><br /><a href="./internal/sysinfo" target="_blank">(or open as text in a new page)</a>', elem_id="sysinfo_download")

                    with gr.Row():
                        with gr.Column(scale=1):
                            sysinfo_check_file = gr.File(label="Check system info for validity", type="binary")
                        with gr.Column(scale=1):
                            sysinfo_check_output = gr.HTML("", elem_id="sysinfo_validity")
                        with gr.Column(scale=100):
                            pass

                with gr.TabItem("Actions", id="actions", elem_id="settings_tab_actions"):
                    request_notifications = gr.Button(value="Request browser notifications", elem_id="request_notifications")
                    download_localization = gr.Button(value="Download localization template", elem_id="download_localization")
                    reload_script_bodies = gr.Button(value="Reload custom script bodies (No ui updates, No restart)", variant="secondary", elem_id="settings_reload_script_bodies")
                    with gr.Row():
                        unload_sd_model = gr.Button(value="Unload All Models", tooltip="Clear all models from RAM and VRAM", elem_id="sett_unload_sd_model")
                        list_loaded_model = gr.Button(value="List Loaded Models", tooltip="Print out all models currently loaded", elem_id="sett_list_loaded_model")
                    with gr.Row():
                        calculate_all_checkpoint_hash = gr.Button(value="Calculate hash for all checkpoint", elem_id="calculate_all_checkpoint_hash")
                        calculate_all_checkpoint_hash_threads = gr.Number(value=1, label="Number of parallel calculations", elem_id="calculate_all_checkpoint_hash_threads", precision=0, minimum=1)

                with gr.TabItem("About", id="about", elem_id="settings_tab_about"):
                    gr.HTML(shared.html("about.html"), elem_id="aikimi_about")

                with gr.TabItem("Licenses", id="licenses", elem_id="settings_tab_licenses") as license_tab:
                    gr.HTML(shared.html("licenses.html"), elem_id="licenses")

                self.show_all_pages = gr.Button(value="Show all pages", elem_id="settings_show_all_pages")
                self.show_one_page = gr.Button(value="Show only one page", elem_id="settings_show_one_page", visible=False)
                self.show_one_page.click(lambda: None)

                self.search_input = gr.Textbox(value="", elem_id="settings_search", max_lines=1, placeholder="Search...", show_label=False)

            def call_func_and_return_text(func, text):
                def handler():
                    t = timer.Timer()
                    func()
                    t.record(text)

                    return f"{text} in {t.total:.1f}s"

                return handler

            license_tab.select(fn=None, _js="populateLicense")

            unload_sd_model.click(fn=call_func_and_return_text(sd_models.unload_model_weights, "Unloaded all models"), outputs=[self.result])

            list_loaded_model.click(fn=call_func_and_return_text(sd_models.list_loaded_weights, "List all models"), outputs=[self.result])

            request_notifications.click(fn=lambda: None, inputs=[], outputs=[], _js="function(){}")

            download_localization.click(fn=lambda: None, inputs=[], outputs=[], _js="download_localization")

            def reload_scripts():
                scripts.reload_script_body_only()
                reload_javascript()  # need to refresh the html page

            reload_script_bodies.click(fn=reload_scripts, inputs=[], outputs=[])

            restart_gradio.click(
                fn=shared.state.request_restart,
                _js="restart_reload",
                inputs=[],
                outputs=[],
            )

            def check_file(x):
                if x is None:
                    return ""

                if sysinfo.check(x.decode("utf8", errors="ignore")):
                    return "Valid"

                return "Invalid"

            sysinfo_check_file.change(
                fn=check_file,
                inputs=[sysinfo_check_file],
                outputs=[sysinfo_check_output],
            )

            diagnostics_tab.select(
                fn=aikimi_diagnostics.render_diagnostics_html,
                inputs=[],
                outputs=[diagnostics_output],
                queue=False,
                show_progress=False,
            )

            diagnostics_refresh.click(
                fn=aikimi_diagnostics.render_diagnostics_html,
                inputs=[],
                outputs=[diagnostics_output],
                queue=False,
                show_progress=False,
            )

            def calculate_all_checkpoint_hash_fn(max_thread):
                from collections import deque
                from concurrent.futures import Future
                from contextlib import ExitStack

                if max_thread is None:
                    max_thread = 1
                requests = sd_models.checkpoint_hash_requests()
                futures = {info: Future() for info in requests}
                pending = deque(futures.items())
                results, checks = {}, {}
                failed = 0

                def write_progress(line):
                    stream = shared.progress_print_out
                    if stream is None:
                        return
                    try:
                        stream.write(line)
                        flush = getattr(stream, "flush", None)
                        if callable(flush):
                            flush()
                    except (OSError, ValueError):
                        # A closed console must not prevent publishing the computed hashes.
                        pass

                def read_hashes():
                    with ExitStack() as stack:
                        scoped = False
                        while True:
                            try:
                                info, future = pending.popleft()
                            except IndexError:
                                return
                            try:
                                # Open lazily so a cache initialization failure belongs to just this file.
                                if not scoped:
                                    stack.enter_context(cache.cache("hashes").connection_scope())
                                    scoped = True
                                future.set_result(info.read_hash())
                            except Exception as e:
                                future.set_exception(e)

                def collect(futures):
                    nonlocal failed
                    for info, future in futures.items():
                        try:
                            result = future.result()
                        except Exception as e:
                            failed += 1
                            errors.display(e, f"calculating hash for {info.filename}")
                            continue
                        if result is not None:
                            yield info, result

                with ThreadPoolExecutor(max_workers=max_thread) as executor:
                    workers = {executor.submit(read_hashes) for _ in range(min(max_thread, len(requests)))}
                    completed = 0
                    last_progress = None
                    # Observe worker failures too, even if a reader exits with a file still pending.
                    for future in as_completed([*workers, *futures.values()]):
                        if future in workers:
                            future.result()
                            continue
                        completed += 1
                        if last_progress is None or completed == len(requests) or time.monotonic() - last_progress >= 1:
                            write_progress(f"{completed} / {len(requests)} \n")
                            last_progress = time.monotonic()

                    # Earlier reads can go stale while the remaining checkpoints are being hashed.
                    for info, (digest, version) in collect(futures):
                        if digest is None:
                            continue
                        request, stable_digest = requests[info]
                        if digest == stable_digest:
                            results[info] = request, digest, version
                        else:
                            checks[info] = executor.submit(info.verified_hash, request, digest, version)
                    results.update(collect(checks))

                succeeded = sd_models.apply_checkpoint_hashes(results)
                skipped = len(requests) - succeeded - failed
                write_progress("Finish calculating hash for all checkpoints\n")
                return f"Checkpoint hashes: {succeeded} succeeded, {skipped} skipped, {failed} failed."

            calculate_all_checkpoint_hash.click(
                fn=calculate_all_checkpoint_hash_fn,
                inputs=[calculate_all_checkpoint_hash_threads],
                outputs=[self.result],
            )

        self.interface = settings_interface

    def add_quicksettings(self):
        with gr.Accordion(label="Quicksettings", open=not opts.quicksettings_accordion_starts_closed) if opts.quicksettings_accordion else nullcontext():
            with gr.Row(elem_id="quicksettings", variant="compact") as quicksettings_row:
                main_entry.make_checkpoint_manager_ui()
                for _i, k, _item in sorted(self.quicksettings_list, key=lambda x: self.quicksettings_names.get(x[1], x[0])):
                    component = create_setting_component(k, is_quicksettings=True)
                    self.component_dict[k] = component

        # Keep the small options bootstrap mounted outside the lazy Settings tab.
        # The UI reads this single value to populate the global `opts` object;
        # settings changes continue to update the same component explicitly.
        self.text_settings = gr.Textbox(
            elem_id="settings_json",
            value=opts.dumpjson(),
            visible="hidden",
        )
        return quicksettings_row

    def add_functionality(self, demo):
        self.submit.click(
            fn=wrap_gradio_call_no_job(lambda *args: self.run_settings(*args), extra_outputs=[gr.skip()]),
            inputs=self.components,
            outputs=[self.text_settings, self.result],
        )

        for _i, k, _item in self.quicksettings_list:
            component = self.component_dict[k]

            if isinstance(component, gr.Textbox):
                methods = [component.submit, component.blur]
            elif hasattr(component, "release"):
                methods = [component.release]
            else:
                methods = [component.change]

            for method in methods:
                method(
                    fn=lambda value, k=k: self.run_settings_single(value, key=k),
                    inputs=[component],
                    outputs=[component, self.text_settings],
                    show_progress=False,
                )

        text_set_checkpoint = gr.Textbox("", elem_id="change_checkpoint_text", visible=False)
        text_set_modules = gr.Textbox("", elem_id="change_modules_text", visible=False)
        button_set_checkpoint = gr.Button("Change Models", elem_id="change_checkpoint", visible=False)

        def _change_model(ckpt: str, vaeTE: str):
            model = sd_models.get_closet_checkpoint_match(ckpt)
            if model is None:
                raise ValueError("The selected checkpoint is unavailable")
            modules = json.loads(vaeTE or "null")
            selection = gr.skip()
            if modules is not None:
                if not isinstance(modules, list):
                    raise ValueError("Expected a list of preferred modules")
                paths = [] if modules == ["Built in"] else main_entry.resolve_module_values(modules)
                selection = gr.update(**main_entry.header_module_selection(paths))
            return gr.update(value=model.filename), selection

        button_set_checkpoint.click(
            fn=_change_model,
            inputs=[text_set_checkpoint, text_set_modules],
            outputs=[main_entry.ui_checkpoint, main_entry.ui_vae],
            **main_entry.MODULE_SELECTION_QUEUE,
            show_progress=False,
        ).success(
            fn=main_entry._load_presets,
            inputs=[main_entry.ui_checkpoint, main_entry.ui_vae, main_entry.ui_forge_unet_dtype, main_entry.ui_forge_preset],
            **main_entry.MODULE_SELECTION_QUEUE,
            show_progress=False,
        )

        # Settings controls are constructed from the current options and component
        # arguments in create_setting_component(). Re-sending every setting on page
        # load is redundant and makes Gradio 6 walk the complete component tree once
        # per output. Reload UI remains the explicit way to pick up external config
        # edits made after the interface was built.
