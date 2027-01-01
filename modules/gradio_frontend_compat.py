"""Exact, fail-closed frontend compatibility patches for the pinned Gradio build."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio
from fastapi import FastAPI, Request, Response
from fastapi.routing import APIRoute
from gradio.routes import App, ORJSONResponse

SUPPORTED_VERSION = "6.17.3"
TABS_ASSET_NAME = "Walkthrough.svelte_svelte_type_style_lang-DBgsQkoF.js"
ORIGINAL_ASSET_SHA256 = "e9be5d9fd700f1521287465e80c768ba326c8d274f094a7cea4ecb8bf4cdb8f5"
PATCHED_ASSET_SHA256 = "9922cc28a6e53f1d22d763cea5347a9d1e8de42811cd9f67fbb704106032f12e"
PATCH_ROUTE_NAME = "aikimi_gradio_tabs_compat"
DATAFRAME_ASSET_NAME = "Index-QH0sWW3Z.js"
DATAFRAME_ORIGINAL_SHA256 = "7faf27d05cb82bea0f5d317748b2908870c3e966a646c459e370fe52890299b3"
DATAFRAME_ROUTE_NAME = "aikimi_gradio_dataframe_compat"
APPTREE_ASSET_NAME = "index-DT-PGBOg.js"
APPTREE_ORIGINAL_SHA256 = "d9705297a4819b6c0e003703334615718c7daf00c1e0024a9b8ca50da745ea33"
APPTREE_ROUTE_NAME = "aikimi_gradio_apptree_compat"
COMPONENT_STATE_ASSET_NAME = "i18n-Cp0K4Pzb.js"
COMPONENT_STATE_ORIGINAL_SHA256 = "99437b42b17ce80dbfbeefd72eca67ab4bf971a8e3e6ef350be6eab9e69997a6"
COMPONENT_STATE_ROUTE_NAME = "aikimi_gradio_component_state_compat"

_DROPDOWN_EDITS = (
    # Single-select calls on_input both on selection and on blur. Only the
    # binding setter sees a user edit; server updates write s.props directly.
    (
        b'on_input:()=>s.dispatch("input")',
        b'on_input:()=>s.shared.elem_id!=="forge_ui_preset"&&s.dispatch("input")',
    ),
    (
        b"set value(v){s.props.value=v}",
        b'set value(v){const changed=s.shared.elem_id==="forge_ui_preset"&&s.props.value!==v;'
        b's.props.value=v;if(changed)s.dispatch("input")}',
    ),
    # In the compiled multiselect, L adds an item, z removes one and already
    # dispatches input, and n holds the draft. Keep programmatic updates silent.
    (
        b"let i=_(pe);",
        b'let i=_(pe);const isModules=r.shared.elem_id==="setting_sd_modules";'
        b'function commitDraft(){if(!isModules)L(t(n));else if(t(n).trim()){'
        b'const value=t(n).trim(),label=t(A).indexOf(value),index=label===-1?t(g).indexOf(value):label;'
        b'const item=index===-1?t(n):index;'
        b'if(!t(i).includes(item)){L(item);r.dispatch("input")}}o(n,"")}',
    ),
    (b't(n)!==""&&(L(t(n)),o(n,""))', b't(n)!==""&&commitDraft()'),
    (b'r.props.allow_custom_value&&(L(t(n)),o(n,""))', b"r.props.allow_custom_value&&commitDraft()"),
    (
        b'function F(e){t(i).includes(e)?z(e):L(e),o(n,""),o(h,null),r.dispatch("input")}',
        b'function F(e){const remove=t(i).includes(e);remove?z(e):L(e),o(n,""),o(h,null),'
        b'(!isModules||!remove)&&r.dispatch("input")}',
    ),
    # Keep the input focused until the clear button has discarded the draft.
    (b'k("click",y,H)', b'isModules&&k("mousedown",y,e=>e.preventDefault()),k("click",y,H)'),
    (b"r.props.value=[],e.preventDefault()", b'r.props.value=[],isModules&&r.dispatch("input"),e.preventDefault()'),
    (b"function fe(e){if(", b"function fe(e){if(isModules&&(e.isComposing||e.keyCode===229))return;if("),
    (
        b'e.key==="Backspace"&&t(n)===""){const a=t(i).slice(0,-1);r.props.value=a.map(l=>typeof l=="number"?t(g)[l]:l)',
        b'e.key==="Backspace"&&t(n)===""&&(!isModules||t(i).length)){const a=t(i).slice(0,-1);'
        b'r.props.value=a.map(l=>typeof l=="number"?t(g)[l]:l),isModules&&r.dispatch("input")',
    ),
)

# always_last gathers the current inputs only after applying the previous
# response. Leave just the superseded output undefined (handle_data skips it).
_BLOCKS_EDITS = (
    (
        b"this.dependencies_by_fn=o,this.client=n,",
        b"this.dependencies_by_fn=o,this.client=n,"
        b'this.forgeModules=n.config?.components?.find(c=>c.props?.elem_id==="setting_sd_modules")?.id,'
        b'this.forgePreset=n.config?.components?.find(c=>c.props?.elem_id==="forge_ui_preset")?.id,'
        b'this.forgeRefresh=n.config?.components?.find(c=>c.props?.elem_id==="forge_refresh_checkpoint")?.id,',
    ),
    # Gradio awaits each listener before gathering the next one's inputs.
    # Start the restore immediately, but let it submit only at its registered
    # position. Dispatch by function so a deferred observer replays only itself.
    (
        b'for(let a=0;a<(i?.length||0);a++){const t=i?i[a]:void 0;',
        b'if(e.type==="event"&&i?.length>1&&this.forgeModules!=null&&('
        b'e.event_name==="input"&&e.target_id===this.forgePreset||'
        b'e.event_name==="click"&&e.target_id===this.forgeRefresh)){'
        b"const core=i.find(d=>this.client.config?.forge_restore_ids?.includes(d.id));"
        b'if(core){let ready;const run=(d,gate)=>this.dispatch({...e,type:"fn",fn_index:d.id,forgeWait:gate});'
        b'const main=run(core,new Promise(resolve=>ready=resolve));'
        b'try{for(const d of i)if(d===core){ready();await main}else await run(d)}'
        b'finally{ready()}return}}'
        b'for(let a=0;a<(i?.length||0);a++){const t=i?i[a]:void 0;',
    ),
    (
        b"await this.handle_data(t.outputs,_.data)",
        b"await this.handle_data(t.outputs,isModuleInput&&this.queue.has(t.id)||"
        b'this.forgeModulesEdited&&e.type==="fn"&&t.targets.some(([,event])=>event==="load")'
        b"?_.data.map((v,i)=>t.outputs[i]===this.forgeModules?void 0:v):"
        b"presetRecovery&&edit!==this.forgePresetEdit?"
        b"_.data.map((v,i)=>t.outputs[i]===this.forgePreset?void 0:v):_.data)",
    ),
    # An unknown name can fail after the user has already removed it.
    # Gradio drains the pending edit on success but leaves it queued on error.
    (
        b'this.submissions.delete(t.id),h.forEach(u=>{this.dispatch({type:"fn",fn_index:u,event_data:null})})',
        b"this.submissions.delete(t.id),isModuleInput&&this.queue.delete(t.id)&&"
        b'this.dispatch({...e,type:"fn",fn_index:t.id}),h.forEach(u=>{'
        b'this.dispatch({type:"fn",fn_index:u,event_data:null,stalePreset:presetInput&&edit!==this.forgePresetEdit})})',
    ),
    # Only explicit restores and preset recovery supersede a deferred save.
    # Other dependencies may return gr.skip(). A shared gr.on queue can
    # contain a pending event from a different component.
    (
        b"this.cancel(t.cancels);const n=gi(",
        b"this.cancel(t.cancels);"
        b'const isModuleInput=this.forgeModules!=null&&t.targets.length===1&&'
        b'e.event_name==="input"&&e.target_id===this.forgeModules;'
        b"const ids=this.client.config?.forge_restore_ids;"
        b"const hasModules=this.forgeModules!=null&&t.outputs.includes(this.forgeModules)&&(!ids||ids.includes(t.id));"
        b"const presetInput=hasModules&&this.forgePreset!=null&&t.targets.length===1&&"
        b'e.event_name==="input"&&e.target_id===this.forgePreset;'
        b'const presetRecovery=hasModules&&this.forgePreset!=null&&e.type==="fn"&&'
        b't.outputs.includes(this.forgePreset)&&t.targets.some(([,event])=>event==="failure");'
        b"if(presetRecovery&&e.stalePreset)continue;"
        b"const restoresModules=presetInput||presetRecovery||hasModules&&this.forgeRefresh!=null&&"
        b'e.event_name==="click"&&e.target_id===this.forgeRefresh;'
        b"if(restoresModules&&this.queue.size)"
        b'for(const dep of this.dependencies_by_event.get("input-"+this.forgeModules)||[])'
        b"if(dep.targets.length===1)this.queue.delete(dep.id);"
        b"const n=gi(",
    ),
    # Late initial lists can revert both the value and the choices. Mark accepted
    # edits and restores per app. A closed accordion may not have mounted its child.
    (
        b"this.queue.add(t.id);continue}t.functions.backend",
        b"this.queue.add(t.id);continue}"
        b"if(isModuleInput||restoresModules)this.forgeModulesEdited=true;"
        b'const field=restoresModules&&(document.getElementById("forge_model_details")||'
        b'document.getElementById("setting_sd_modules"));'
        b"const hold=field&&(!field.inert||field.forgeRestores);"
        b"if(hold){field.forgeRestores=(field.forgeRestores||0)+1;field.inert=true}"
        # Reserve a place before gathering inputs, then wait before submitting.
        # The promise also identifies the latest preset edit across a recovery.
        b"const previous=restoresModules&&this.forgeRestore;let release;"
        b"if(restoresModules)this.forgeRestore=new Promise(done=>release=done);"
        b"if(presetInput)this.forgePresetEdit=this.forgeRestore;"
        b"const edit=this.forgePresetEdit;"
        b"try{t.functions.backend",
    ),
    (
        b"}=t.get_triggers();try{let E=null;",
        b"}=t.get_triggers();if(previous)await previous;if(e.forgeWait)await e.forgeWait;try{let E=null;",
    ),
    (
        b"}}}}create(e){const i=new Map",
        b"}}finally{release?.(previous);if(hold&&--field.forgeRestores===0){field.inert=false;delete field.forgeRestores}}"
        b"}}}create(e){const i=new Map",
    ),
)

_MODULE_INPUT_ASSETS = (
    (
        "multiselect",
        "Index-B9iPztGM.js",
        "7a9deb0317c28bc1cd17fae79af0d222d3186cda410802ba840c142f2a0a24df",
        _DROPDOWN_EDITS,
    ),
    ("blocks", "Blocks-IWJfIfJH.js", "1f09b368cfae845a73452e3514724e89b07eb9769d20201b9a5db69f4f636b09", _BLOCKS_EDITS),
)

# Component callbacks update mounted state separately from the source props.
# Reapplying unchanged source fields would overwrite newer callback/user values.
# Snapshot raw source fields after initialization and compare only source changes.
# Reusing a wrapper for another component ID still applies all new source fields.
_ORIGINAL_COMPONENT_STATE_SYNC = (
    b"this.register_component(t.shared_props.id,this.set_data.bind(this),this.get_data.bind(this)),"
    b"Le(()=>{for(const n in t.shared_props)this._is_i18n_managed(`shared.${n}`,t.shared_props[n])"
    b'||(this.shared[n]=t.shared_props[n]);for(const n in t.props)n!=="i18n_store"&&'
    b"(this._is_i18n_managed(`props.${n}`,t.props[n])||(this.props[n]=t.props[n]));"
)
_CHANGED_COMPONENT_STATE_SYNC = (
    b"this.register_component(t.shared_props.id,this.set_data.bind(this),this.get_data.bind(this));"
    b"let o={...t.shared_props},a={...t.props};"
    b"Le(()=>{const r=!Object.is(o.id,t.shared_props.id);"
    b"for(const n in t.shared_props)(r||!Object.hasOwn(o,n)||!Object.is(o[n],t.shared_props[n]))&&"
    b"(this._is_i18n_managed(`shared.${n}`,t.shared_props[n])||(this.shared[n]=t.shared_props[n]));"
    b'for(const n in t.props)n!=="i18n_store"&&(r||!Object.hasOwn(a,n)||!Object.is(a[n],t.props[n]))&&'
    b"(this._is_i18n_managed(`props.${n}`,t.props[n])||(this.props[n]=t.props[n]));"
    b"o={...t.shared_props},a={...t.props};"
)

# Svelte must see the original reads when tracking dependencies, running
# teardowns (which can see old values), or reading another batch's snapshot.
_SVELTE_TRACKING = b"function Rn(){return w!==null&&!W}"
_SVELTE_RUNTIME = (
    "index-CTFdGFMX.js",
    "0d0d3c39149d2f9f7eea05fbea3050b81d041f4c3872402a1365c8815579ff18",
    ((_SVELTE_TRACKING, _SVELTE_TRACKING + b"export function forgeNeedsDfs(){return Rn()||ze||D!==null}"),),
)

# A cached older runtime has no guard. In that case always use Gradio's DFS.
# Keep the first proxy in DFS order. Visibility can replace children while
# assigning the same root, and rerender replaces children without a root write.
_APPTREE_RUNTIME_IMPORT = b'import{aa as R,Z as U,$ as W,G as u}from"./index-CTFdGFMX.js";'
_INDEXED_APPTREE_ROOT = (
    b"set root(s){this.#nodes=null,W(this.#a,s,!0)}"
    b"#nodes;#find(s){const root=this.root;"
    b"if(forgeRuntime.forgeNeedsDfs?.()!==false)return _(root,s);"
    b"if(s!==s)return null;"
    b"if(!this.#nodes){const nodes=new Map;"
    b"function visit(node){const {id,children}=node;if(!nodes.has(id))nodes.set(id,node);"
    b"if(children)for(const child of children)visit(child)}"
    b"visit(root);this.#nodes=nodes}return this.#nodes.get(s)??null}"
)
_ORIGINAL_APPTREE_VISIBILITY_SYNC = b"async update_state(s,i,e=!0){const r=_(this.root,s);let n=!1;"
_REACTIVE_APPTREE_VISIBILITY_SYNC = (
    b"async update_state(s,i,e=!0){const r=this.#find(s);"
    b'r&&"visible"in i&&(r.original_visibility=i.visible,i.visible===!1&&this.#n.delete(s));let n=!1;'
)

# Keep pending partial updates until registration's tick, merging newer mounted
# updates before replay. All callback sites share this path; loading status stays
# outside the buffer, as in the wheel's original unmounted update path.
_ORIGINAL_APPTREE_PENDING_REPLAY = b"r&&(this.#r.delete(s),u().then(()=>{const n=this.#s.get(s);n&&n(r)}))"
_COALESCED_APPTREE_PENDING_REPLAY = (
    b"r&&u().then(()=>{const r=this.#r.get(s);r&&this.#s.get(s)&&(this.#r.delete(s),this.#v(s,r))})"
)
_ORIGINAL_APPTREE_REGISTERED_UPDATE = b"const o=this.#s.get(s);if(o)o&&o(i);else{"
_COALESCED_APPTREE_REGISTERED_UPDATE = b"if(!this.#v(s,i)){"
_ORIGINAL_APPTREE_CHILD_UPDATE = (
    b"s.children.forEach(e=>{const r=this.#s.get(e.id);r&&r(i),this.update_visibility(e,i)})"
)
_COALESCED_APPTREE_CHILD_UPDATE = b"s.children.forEach(e=>{this.#v(e.id,i),this.update_visibility(e,i)})"
_ORIGINAL_APPTREE_TAB_PARENT_UPDATE = b"const h=this.#s.get(e.id);h&&h({initial_tabs:e.props.props.initial_tabs})"
_COALESCED_APPTREE_TAB_PARENT_UPDATE = b"this.#v(e.id,{initial_tabs:e.props.props.initial_tabs})"
_ORIGINAL_APPTREE_PREPARE = b"prepare(){const[s,i]=I(this.#e);this.#l=s,this.#c=i}"
_COALESCED_APPTREE_PREPARE = (
    b"#v(s,i){const e=this.#s.get(s);if(!e)return!1;const r=this.#r.get(s);"
    b"if(r){const{loading_status:n,...o}=i;Object.assign(r,o)}return e(i),!0}" + _ORIGINAL_APPTREE_PREPARE
)

# The virtualizer changes its count but only notifies Svelte for the first 0->N
# transition. Notify on every count change so later additions/removals render.
_ORIGINAL_TABLE_RESIZE = b"r===0&&o>0&&n.measure(),r=o"
_REACTIVE_TABLE_RESIZE = b"r!==o&&n.measure(),r=o"

# Compiled header and empty-row conditions index their count tuples directly.
# Preserve explicit settings and default missing tuples to the current dimensions.
_ORIGINAL_DATAFRAME_COL_COUNT = b"get col_count(){return r.props.col_count}"
_GUARDED_DATAFRAME_COL_COUNT = b'get col_count(){return r.props.col_count??[l(M).length,"fixed"]}'
_ORIGINAL_DATAFRAME_ROW_COUNT = b"get row_count(){return r.props.row_count}"
_GUARDED_DATAFRAME_ROW_COUNT = b'get row_count(){return r.props.row_count??[l(I).length,"fixed"]}'

# Gradio 6.17.3 predates the upstream Tabs mount-storm fix in PR #13509.
# These are exact compiled snippets from that one audited wheel. The bounded
# workaround disables overflow measurement, batches initial_tabs updates, and
# skips unchanged per-Tab registration invalidations. Visibility, labels, and
# interactivity updates still synchronize both the registry and visible tabs.
# Any upstream byte change fails
# before the server listens and requires a fresh compatibility review.
_ORIGINAL_OVERFLOW_FUNCTION = (
    b"async function ne(){if(!e(m)||(await Ce(),await new Promise(n=>requestAnimationFrame(n)),!e(m)))return;"
    b"const t=e(m).clientWidth;let s=0,_=e(l).length;for(let n=0;n<e(l).length;n++){const g=e(l)[n];"
    b'if(!g||g.visible===!1||g.visible==="hidden")continue;const z=e(T)[g.id];if(!z)continue;'
    b's+=z.getBoundingClientRect().width;const Y=e(l).slice(n+1).some(A=>A&&A.visible!==!1&&A.visible!=="hidden")?t-$e:t;'
    b"if(s>Y){_=n;break}}d(he,e(l).slice(0,_)),d(I,e(l).slice(_)),d(le,pe(v())),"
    b"d(we,e(I).filter(n=>n&&n.visible!==!1).length>0)}"
)

_NO_OVERFLOW_FUNCTION = b"async function ne(){}"

_ORIGINAL_INITIAL_TAB_SYNC = (
    b"function Se(t){Ce().then(()=>{for(let s=0;s<t.length;s++)t[s]&&!ae.has(s)&&J(l,e(l)[s]=t[s])})}"
)
_STATIC_INITIAL_TAB_SYNC = (
    # Property-only updates can omit this list; keep the registered tab state.
    b"function Se(t){if(!Array.isArray(t))return;Ce().then(()=>{const s=t.map((n,_)=>"
    b"ae.has(_)&&e(l)[_]?.id===n?.id?e(l)[_]:n);d(l,s),d(he,s),d(I,[]),d(le,!1),d(we,!1)})}"
)

_ORIGINAL_TAB_REGISTRATION = (
    b"register_tab:(t,s)=>(ae.add(s),J(l,e(l)[s]=t),"
    b"v()===!1&&t.visible!==!1&&t.interactive&&(N(P,t.id),N(X,s)),s),"
    b"unregister_tab:(t,s)=>{ae.delete(s),v()===t.id&&N(P,e(l)[0]?.id||!1),"
    b"J(l,e(l)[s]=null)},selected_tab:P,selected_tab_index:X"
)
_STATIC_TAB_REGISTRATION = (
    b"register_tab:(t,s)=>{ae.add(s);const _=e(l)[s];"
    b"if(!_||Object.keys(t).some(n=>_[n]!==t[n])){const n=e(l).slice();n[s]=t;d(l,n),d(he,n)}"
    b'if(v()===t.id&&(t.visible===!1||t.visible==="hidden")){const n=e(l).findIndex(A=>'
    b'A&&A.visible!==!1&&A.visible!=="hidden"&&A.interactive);N(P,n<0?!1:e(l)[n].id),N(X,n)}'
    b'return v()===!1&&t.visible!==!1&&t.visible!=="hidden"&&t.interactive&&(N(P,t.id),N(X,s)),s},'
    b"unregister_tab:(t,s)=>{ae.delete(s),v()===t.id&&N(P,e(l)[0]?.id||!1);"
    b"if(e(l)[s]?.id===t.id){const _=e(l).slice();_[s]=null;d(l,_),d(he,_)}},"
    b"selected_tab:P,selected_tab_index:X"
)


class GradioFrontendCompatibilityError(RuntimeError):
    """Raised when the pinned third-party asset no longer matches the audited build."""


@dataclass(frozen=True)
class PatchedFrontendAsset:
    filename: str
    content: bytes
    original_sha256: str
    patched_sha256: str


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _replace_exact(source: bytes, old: bytes, new: bytes, description: str) -> bytes:
    if source.count(old) != 1:
        raise GradioFrontendCompatibilityError(
            f"The audited Gradio {description} snippet was not found exactly once; "
            "the compatibility patch was not applied."
        )
    return source.replace(old, new, 1)


def _build_edited_asset(
    filename: str, digest: str, edits: tuple[tuple[bytes, bytes], ...]
) -> PatchedFrontendAsset:
    if gradio.__version__ != SUPPORTED_VERSION:
        raise GradioFrontendCompatibilityError(f"Unsupported Gradio version for the {filename} compatibility patch.")
    path = Path(gradio.__file__).resolve().parent / "templates/frontend/assets" / filename
    content = path.read_bytes()
    if _sha256(content) != digest:
        raise GradioFrontendCompatibilityError(f"The Gradio {filename} asset does not match the audited SHA-256.")
    for index, (old, new) in enumerate(edits, 1):
        content = _replace_exact(content, old, new, f"{filename} #{index}")
    return PatchedFrontendAsset(filename, content, digest, _sha256(content))


def _asset_path() -> Path:
    package_root = Path(gradio.__file__).resolve().parent
    asset = package_root / "templates" / "frontend" / "assets" / TABS_ASSET_NAME
    resolved = asset.resolve()
    if not resolved.is_relative_to(package_root) or not resolved.is_file():
        raise GradioFrontendCompatibilityError(
            "The audited Gradio tabs asset is missing; reinstall the pinned dependencies."
        )
    return resolved


def build_patched_tabs_asset() -> PatchedFrontendAsset:
    """Read and patch the exact audited Gradio asset without changing site-packages."""

    if gradio.__version__ != SUPPORTED_VERSION:
        raise GradioFrontendCompatibilityError(
            f"Gradio {gradio.__version__} is not supported by the tabs compatibility patch; "
            f"expected {SUPPORTED_VERSION}."
        )

    source = _asset_path().read_bytes()
    source_hash = _sha256(source)
    if source_hash != ORIGINAL_ASSET_SHA256:
        raise GradioFrontendCompatibilityError(
            "The Gradio tabs asset does not match the audited SHA-256; the compatibility patch was not applied."
        )
    patched = _replace_exact(
        source,
        _ORIGINAL_OVERFLOW_FUNCTION,
        _NO_OVERFLOW_FUNCTION,
        "overflow function",
    )
    patched = _replace_exact(
        patched,
        _ORIGINAL_INITIAL_TAB_SYNC,
        _STATIC_INITIAL_TAB_SYNC,
        "initial-tab sync",
    )
    patched = _replace_exact(
        patched,
        _ORIGINAL_TAB_REGISTRATION,
        _STATIC_TAB_REGISTRATION,
        "registration",
    )
    if patched == source:
        raise GradioFrontendCompatibilityError("The Gradio tabs compatibility patch did not apply cleanly.")
    patched_hash = _sha256(patched)
    if patched_hash != PATCHED_ASSET_SHA256:
        raise GradioFrontendCompatibilityError("The patched Gradio tabs asset does not match the audited SHA-256.")

    return PatchedFrontendAsset(
        filename=TABS_ASSET_NAME,
        content=patched,
        original_sha256=source_hash,
        patched_sha256=patched_hash,
    )


def _validate_patched_asset(asset: PatchedFrontendAsset) -> None:
    if (
        asset.filename != TABS_ASSET_NAME
        or asset.original_sha256 != ORIGINAL_ASSET_SHA256
        or asset.patched_sha256 != PATCHED_ASSET_SHA256
        or _sha256(asset.content) != PATCHED_ASSET_SHA256
    ):
        raise GradioFrontendCompatibilityError("The prepared Gradio tabs asset failed integrity validation.")


def install_gradio_tabs_compatibility_route(
    app: FastAPI,
    asset: PatchedFrontendAsset | None = None,
) -> PatchedFrontendAsset:
    """Serve the audited tabs patch before Gradio's generic assets route."""

    existing = next(
        (route for route in app.router.routes if getattr(route, "name", None) == PATCH_ROUTE_NAME),
        None,
    )
    if existing is not None:
        return existing.endpoint.__aikimi_patched_asset__

    asset = asset or build_patched_tabs_asset()
    _validate_patched_asset(asset)
    runtime = _build_edited_asset(*_SVELTE_RUNTIME)
    _install_asset_route(app, build_patched_apptree_asset(), APPTREE_ROUTE_NAME)
    _install_asset_route(app, runtime, "aikimi_gradio_svelte_compat")
    return _install_asset_route(app, asset, PATCH_ROUTE_NAME)


def build_patched_apptree_asset() -> PatchedFrontendAsset:
    """Reuse state lookups and synchronize visibility and pending updates during lazy mounting."""
    if gradio.__version__ != SUPPORTED_VERSION:
        raise GradioFrontendCompatibilityError("Unsupported Gradio version for the app tree compatibility patch.")
    path = Path(gradio.__file__).resolve().parent / "templates/frontend/assets" / APPTREE_ASSET_NAME
    source = path.read_bytes()
    if _sha256(source) != APPTREE_ORIGINAL_SHA256:
        raise GradioFrontendCompatibilityError("The Gradio app tree asset does not match the audited SHA-256.")
    patched = _replace_exact(
        source, _ORIGINAL_APPTREE_VISIBILITY_SYNC, _REACTIVE_APPTREE_VISIBILITY_SYNC, "visibility sync"
    )
    for old, new, description in (
        (
            _APPTREE_RUNTIME_IMPORT,
            _APPTREE_RUNTIME_IMPORT + b'import*as forgeRuntime from"./index-CTFdGFMX.js";',
            "Svelte runtime import",
        ),
        (b"set root(s){W(this.#a,s,!0)}", _INDEXED_APPTREE_ROOT, "root setter"),
        (b"o.children=n.children}", b"o.children=n.children,this.#nodes=null}", "rerender"),
        (b"const i=this.#h.get(s),e=_(this.root,s);", b"const i=this.#h.get(s),e=this.#find(s);", "state lookup"),
        (_ORIGINAL_APPTREE_PENDING_REPLAY, _COALESCED_APPTREE_PENDING_REPLAY, "pending replay"),
        (_ORIGINAL_APPTREE_REGISTERED_UPDATE, _COALESCED_APPTREE_REGISTERED_UPDATE, "registered update"),
        (_ORIGINAL_APPTREE_CHILD_UPDATE, _COALESCED_APPTREE_CHILD_UPDATE, "child update"),
        (_ORIGINAL_APPTREE_TAB_PARENT_UPDATE, _COALESCED_APPTREE_TAB_PARENT_UPDATE, "tab-parent update"),
        (_ORIGINAL_APPTREE_PREPARE, _COALESCED_APPTREE_PREPARE, "pending-update helper"),
    ):
        patched = _replace_exact(patched, old, new, description)
    return PatchedFrontendAsset(APPTREE_ASSET_NAME, patched, APPTREE_ORIGINAL_SHA256, _sha256(patched))


def build_patched_dataframe_asset() -> PatchedFrontendAsset:
    """Keep the wheel untouched and reject unaudited Gradio table builds."""
    if gradio.__version__ != SUPPORTED_VERSION:
        raise GradioFrontendCompatibilityError("Unsupported Gradio version for the dataframe compatibility patch.")
    path = Path(gradio.__file__).resolve().parent / "templates/frontend/assets" / DATAFRAME_ASSET_NAME
    source = path.read_bytes()
    if _sha256(source) != DATAFRAME_ORIGINAL_SHA256 or source.count(_ORIGINAL_TABLE_RESIZE) != 1:
        raise GradioFrontendCompatibilityError("The Gradio dataframe asset does not match the audited SHA-256.")
    patched = source.replace(_ORIGINAL_TABLE_RESIZE, _REACTIVE_TABLE_RESIZE, 1)
    patched = _replace_exact(
        patched, _ORIGINAL_DATAFRAME_COL_COUNT, _GUARDED_DATAFRAME_COL_COUNT, "dataframe column-count getter"
    )
    patched = _replace_exact(
        patched, _ORIGINAL_DATAFRAME_ROW_COUNT, _GUARDED_DATAFRAME_ROW_COUNT, "dataframe row-count getter"
    )
    return PatchedFrontendAsset(DATAFRAME_ASSET_NAME, patched, DATAFRAME_ORIGINAL_SHA256, _sha256(patched))


def build_patched_component_state_asset() -> PatchedFrontendAsset:
    """Keep newer mounted values when unchanged source props are synchronized."""
    if gradio.__version__ != SUPPORTED_VERSION:
        raise GradioFrontendCompatibilityError(
            "Unsupported Gradio version for the component state compatibility patch."
        )
    path = Path(gradio.__file__).resolve().parent / "templates/frontend/assets" / COMPONENT_STATE_ASSET_NAME
    source = path.read_bytes()
    if _sha256(source) != COMPONENT_STATE_ORIGINAL_SHA256:
        raise GradioFrontendCompatibilityError("The Gradio component state asset does not match the audited SHA-256.")
    patched = _replace_exact(
        source, _ORIGINAL_COMPONENT_STATE_SYNC, _CHANGED_COMPONENT_STATE_SYNC, "component state sync"
    )
    return PatchedFrontendAsset(COMPONENT_STATE_ASSET_NAME, patched, COMPONENT_STATE_ORIGINAL_SHA256, _sha256(patched))


def _install_asset_route(app: FastAPI, asset: PatchedFrontendAsset, route_name: str) -> PatchedFrontendAsset:

    async def serve_patched_tabs(request: Request) -> Response:
        etag = f'"{asset.patched_sha256}"'
        headers = {
            "Cache-Control": "max-age=0, must-revalidate",
            "ETag": etag,
            "X-Aikimi-Gradio-Compat": SUPPORTED_VERSION,
            "X-Content-Type-Options": "nosniff",
        }
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(asset.content, media_type="text/javascript", headers=headers)

    serve_patched_tabs.__aikimi_patched_asset__ = asset
    route = APIRoute(
        path=f"/assets/{asset.filename}",
        endpoint=serve_patched_tabs,
        methods=["GET", "HEAD"],
        name=route_name,
        include_in_schema=False,
    )
    app.router.routes.insert(0, route)
    return asset


def create_gradio_compatibility_app(
    asset: PatchedFrontendAsset,
    *,
    app_kwargs: Mapping[str, Any] | None = None,
    debug: bool = False,
) -> App:
    """Prepare Gradio's FastAPI app with the exact route before a listener starts."""

    prepared_kwargs = dict(app_kwargs or {})
    prepared_kwargs.setdefault("default_response_class", ORJSONResponse)
    prepared_app = App(debug=debug, **prepared_kwargs)
    _install_asset_route(prepared_app, build_patched_dataframe_asset(), DATAFRAME_ROUTE_NAME)
    _install_asset_route(prepared_app, build_patched_component_state_asset(), COMPONENT_STATE_ROUTE_NAME)
    for name, filename, digest, edits in _MODULE_INPUT_ASSETS:
        asset_patch = _build_edited_asset(filename, digest, edits)
        _install_asset_route(prepared_app, asset_patch, f"aikimi_gradio_{name}_compat")
    install_gradio_tabs_compatibility_route(prepared_app, asset)
    return prepared_app
