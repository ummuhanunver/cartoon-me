import sys
import streamlit as st

if not st.runtime.exists():
    print(
        'Please start Cartoon Me! using "#1 - Start App (Windows).bat", '
        '"#1 - Start App (Mac-Linux Terminal).sh", or: python -m streamlit run app.py'
    )
    sys.exit(0)

import base64
import html
import random
import time
import uuid
from pathlib import Path

from PIL import Image

from filters.registry import FILTERS, POST_PARAMS, get_default_params
from utils.image_processing import run_filter
from utils.image_utils import (
    compute_image_hash,
    decode_uploaded_image,
    encode_image_bytes,
    make_interactive_compare_html,
    make_preview_copy,
)
from utils.result_tray import (
    cleanup_stale_sessions,
    clear_tray,
    delete_entry,
    get_session_dir,
    handle_new_image,
    prune_missing_entries,
    restore_entry_settings,
    save_entry,
    toggle_pin,
)

ASSET_DIR = Path(__file__).parent / "assets"


@st.cache_data(show_spinner=False)
def _load_asset_data_url(image_path_str: str, max_side: int = 600) -> str:
    """Load an asset image, downscale for UI cards/banners, and return a JPEG data URL."""
    import io

    path = Path(image_path_str)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:12]
        cleanup_stale_sessions(current_session_id=st.session_state.session_id)

    if "tray_entries" not in st.session_state:
        st.session_state.tray_entries = []
    else:
        st.session_state.tray_entries = prune_missing_entries(st.session_state.tray_entries)

    first_filter = next(iter(FILTERS))
    if "selected_filter" not in st.session_state or st.session_state.selected_filter not in FILTERS:
        st.session_state.selected_filter = first_filter

    if "intensity_value" not in st.session_state:
        st.session_state.intensity_value = 75
    if "widget_intensity" not in st.session_state:
        st.session_state.widget_intensity = st.session_state.intensity_value

    if "filter_params" not in st.session_state:
        st.session_state.filter_params = {
            name: get_default_params(name) for name in FILTERS
        }
    else:
        for name in FILTERS:
            if name not in st.session_state.filter_params:
                st.session_state.filter_params[name] = get_default_params(name)

    if "mix_settings" not in st.session_state:
        st.session_state.mix_settings = {
            name: {"mix_filter": "None", "mix_amount": 45, "mix_mode": "Layer"}
            for name in FILTERS
        }
    else:
        for name in FILTERS:
            if name not in st.session_state.mix_settings:
                st.session_state.mix_settings[name] = {
                    "mix_filter": "None",
                    "mix_amount": 45,
                    "mix_mode": "Layer",
                }

    if "current_image_hash" not in st.session_state:
        st.session_state.current_image_hash = None
    if "decoded_images" not in st.session_state:
        st.session_state.decoded_images = {}
    if "preview_cache" not in st.session_state:
        st.session_state.preview_cache = {}
    if "fullres_cache" not in st.session_state:
        st.session_state.fullres_cache = {}
    if "confirm_clear_pinned" not in st.session_state:
        st.session_state.confirm_clear_pinned = False


def _sync_widget_params_for(filter_name: str, values: dict) -> None:
    for key, val in values.items():
        st.session_state[f"widget_param_{filter_name}_{key}"] = val


def _sync_widget_mix_for(filter_name: str, mix_cfg: dict) -> None:
    st.session_state[f"widget_mix_filter_{filter_name}"] = mix_cfg.get("mix_filter", "None")
    st.session_state[f"widget_mix_amount_{filter_name}"] = int(mix_cfg.get("mix_amount", 45))
    st.session_state[f"widget_mix_mode_{filter_name}"] = mix_cfg.get("mix_mode", "Layer")


def _detect_matching_preset(filter_name: str, values: dict) -> str:
    presets = FILTERS[filter_name].get("presets", {})
    defaults = get_default_params(filter_name)
    for preset_name in ("Default", "Subtle", "Strong"):
        if preset_name not in presets:
            continue
        expected = dict(defaults)
        expected.update(presets[preset_name])
        matches = True
        for k, exp_v in expected.items():
            cur_v = values.get(k, exp_v)
            if isinstance(exp_v, float):
                if abs(float(cur_v) - exp_v) > 1e-4:
                    matches = False
                    break
            elif cur_v != exp_v:
                matches = False
                break
        if matches:
            return preset_name
    return "Custom"


def _apply_preset_callback(filter_name: str) -> None:
    preset_name = st.session_state.get(f"preset_choice_{filter_name}", "Default")
    presets = FILTERS[filter_name].get("presets", {})
    if preset_name in presets:
        new_vals = get_default_params(filter_name)
        new_vals.update(presets[preset_name])
        st.session_state.filter_params[filter_name] = new_vals
        _sync_widget_params_for(filter_name, new_vals)


def _reset_defaults_callback(filter_name: str) -> None:
    defaults = get_default_params(filter_name)
    st.session_state.filter_params[filter_name] = dict(defaults)
    _sync_widget_params_for(filter_name, defaults)
    default_mix = {"mix_filter": "None", "mix_amount": 45, "mix_mode": "Layer"}
    st.session_state.mix_settings[filter_name] = dict(default_mix)
    _sync_widget_mix_for(filter_name, default_mix)
    st.session_state[f"preset_choice_{filter_name}"] = "Default"


def _clear_mix_callback(filter_name: str) -> None:
    default_mix = {"mix_filter": "None", "mix_amount": 45, "mix_mode": "Layer"}
    st.session_state.mix_settings[filter_name] = dict(default_mix)
    _sync_widget_mix_for(filter_name, default_mix)


def _mix_effect_callback() -> None:
    names = list(FILTERS.keys())
    if len(names) < 2:
        return
    cur_primary = st.session_state.get("selected_filter", names[0])
    cur_secondary = st.session_state.mix_settings.get(cur_primary, {}).get("mix_filter", "None")
    fun_pairs = [
        ("Cartoon", "Neon Glow"),
        ("Watercolor", "Pencil Sketch"),
        ("Pop Art", "Halftone"),
        ("Pixel Art", "Vintage Film"),
        ("Neon Glow", "Pixel Art"),
        ("Halftone", "Vintage Film"),
        ("Cartoon", "Halftone"),
        ("Pencil Sketch", "Vintage Film"),
    ]
    all_pairs = [(a, b) for a in names for b in names if a != b]
    candidates = [p for p in fun_pairs if p[0] in FILTERS and p[1] in FILTERS and p != (cur_primary, cur_secondary)]
    if not candidates:
        candidates = [p for p in all_pairs if p != (cur_primary, cur_secondary)] or all_pairs
    primary, secondary = random.choice(candidates)

    st.session_state.selected_filter = primary
    new_intensity = random.randint(60, 90)
    st.session_state.intensity_value = new_intensity
    st.session_state.widget_intensity = new_intensity

    presets = FILTERS[primary].get("presets", {})
    chosen_preset = random.choice(["Default", "Strong"]) if "Strong" in presets else "Default"
    new_vals = get_default_params(primary)
    if chosen_preset in presets:
        new_vals.update(presets[chosen_preset])
    st.session_state.filter_params[primary] = new_vals
    _sync_widget_params_for(primary, new_vals)
    st.session_state[f"preset_choice_{primary}"] = chosen_preset

    mix_cfg = {
        "mix_filter": secondary,
        "mix_amount": random.randrange(35, 75, 5),
        "mix_mode": random.choice(["Layer", "Blend"]),
    }
    st.session_state.mix_settings[primary] = mix_cfg
    _sync_widget_mix_for(primary, mix_cfg)


def _get_fullres_download_bytes(
    image_hash: str,
    filter_name: str,
    intensity: int,
    params: dict,
    fmt: str,
    quality: int,
    fallback_preview_path: str | None = None,
) -> bytes:
    frozen_params = tuple(sorted(params.items()))
    cache_key = (image_hash, filter_name, int(intensity), frozen_params, fmt.upper(), int(quality))
    cached = st.session_state.fullres_cache.get(cache_key)
    if cached is not None:
        return cached

    img_entry = st.session_state.decoded_images.get(image_hash)
    if img_entry is not None:
        rendered = run_filter(filter_name, img_entry["full"], intensity=intensity, params=params)
    elif fallback_preview_path and Path(fallback_preview_path).is_file():
        import numpy as np

        with Image.open(fallback_preview_path) as im:
            rendered = np.asarray(im.convert("RGB"))
    else:
        return b""

    data = encode_image_bytes(rendered, fmt=fmt, quality=quality)
    st.session_state.fullres_cache[cache_key] = data
    return data


_init_session_state()
session_dir = get_session_dir(st.session_state.session_id)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root {--bg:#10091f;--panel:#211438;--pink:#ed45c8;--purple:#9b4dff;--yellow:#e8ff00;--muted:#b9abc9;}
html,body,[data-testid="stAppViewContainer"]{background:radial-gradient(circle at 8% 12%,rgba(130,44,210,.2),transparent 25%),radial-gradient(circle at 92% 8%,rgba(237,69,200,.14),transparent 23%),var(--bg);color:#fffaff;font-family:'DM Sans',sans-serif;scroll-behavior:smooth}
[data-testid="stHeader"],[data-testid="stMain"]{background:transparent}
.block-container{max-width:1450px;padding-top:1.5rem;padding-bottom:3rem}
.hero{text-align:center;padding:2.3rem 0 1.3rem}
.kicker{color:#d6c5ec;text-transform:uppercase;letter-spacing:.24em;font-size:.72rem;font-weight:800}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:clamp(3.4rem,8vw,6.8rem);line-height:.98;font-weight:800;letter-spacing:-.07em;color:#fffaff;margin:.65rem 0}
.hero-title span{color:var(--yellow);font-style:italic}
.hero-ribbon{display:table;margin:.7rem auto;padding:.45rem 1.8rem;background:var(--pink);color:#190b25;font-size:clamp(1rem,2vw,1.4rem);font-weight:900;font-style:italic;transform:rotate(-1.5deg);border-radius:5px 18px;box-shadow:5px 5px 0 rgba(155,77,255,.4)}
.hero-copy{color:#d8cde5;font-size:1.05rem;margin:1.1rem auto 0;max-width:620px}
.hero-note{display:inline-block;margin-top:1.1rem;color:#e8ff00;border:1px solid rgba(232,255,0,.4);padding:.45rem 1rem;border-radius:99px;font-size:.75rem;letter-spacing:.1em}
.section-kicker{color:#e8ff00;font-size:.73rem;letter-spacing:.18em;font-weight:800;text-transform:uppercase;margin:2.2rem 0 .5rem}
.section-title{font-family:'Space Grotesk',sans-serif;color:#fffaff;font-size:2rem;font-weight:800;letter-spacing:-.04em;margin:0 0 .45rem}
.section-copy{color:#b9abc9;margin:0 0 1.3rem}
.neon-rule{height:1px;background:linear-gradient(90deg,transparent,#7542a6,#ed45c8,#7542a6,transparent);margin:1.6rem 0 2rem}
.marquee-shell{overflow:hidden;border:1px solid #7542a6;border-radius:20px;background:linear-gradient(110deg,rgba(52,28,77,.95),rgba(28,15,45,.95));padding:1rem 0;box-shadow:0 12px 35px rgba(0,0,0,.25)}
.marquee-track{display:flex;width:max-content;gap:1rem;animation:slide 27s linear infinite}
.marquee-shell:hover .marquee-track{animation-play-state:paused}
.marquee-card{position:relative;width:310px;height:176px;flex-shrink:0;overflow:hidden;border-radius:17px;border:1.5px solid #b65cff;background:#26143a;box-shadow:0 0 14px rgba(185,75,255,.25)}
.marquee-card img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block}
.marquee-card::after{content:"";position:absolute;inset:0;background:rgba(12,5,22,.25)}
.marquee-name{position:absolute;z-index:2;inset:0;display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-weight:800;color:#fff;font-size:2rem;letter-spacing:-.04em;text-align:center;text-shadow:0 3px 8px #000}
.marquee-tag{display:none}
@keyframes slide{from{transform:translateX(0)}to{transform:translateX(-50%)}}
.anchor-gap{height:1rem}
.panel{background:linear-gradient(145deg,rgba(47,30,69,.88),rgba(27,16,44,.94));border:1px solid #68419a;border-radius:18px;padding:1.15rem}
.panel-heading{color:#fffaff;font-family:'Space Grotesk',sans-serif;font-size:1.15rem;font-weight:700;margin-bottom:.6rem}
.muted{color:var(--muted);font-size:.84rem}
.tile-emoji{font-size:1.8rem}
[data-testid="stSelectbox"]>div>div{background:#1b102d!important;border:1px solid #7950a8!important;border-radius:12px!important;color:white!important}
[data-testid="stSlider"] label,[data-testid="stFileUploader"] label{color:#eee4fa!important;font-weight:700!important}
[data-testid="stFileUploader"] section{background:rgba(26,15,43,.8)!important;border:2px dashed #b14cff!important;border-radius:17px!important}
[data-testid="stFileUploader"] section *{color:#eee4fa!important}
[data-testid="stFileUploader"] button{background:#392153!important;color:white!important;border:1px solid #9b4dff!important;border-radius:9px!important}
.stButton>button{border-radius:999px!important;min-height:2.55rem;font-weight:800!important;border:1px solid #b45cff!important;background:linear-gradient(100deg,#8b35df,#d83fbd)!important;color:white!important}
.stButton>button:hover{border-color:var(--yellow)!important;box-shadow:0 0 18px rgba(237,69,200,.35)}
[data-testid="stDownloadButton"] button{border-radius:999px!important;min-height:2.55rem;font-weight:800!important;background:transparent!important;color:white!important;border:1px solid #bd54ff!important}
[data-testid="stImage"] img{border-radius:14px;border:1px solid rgba(180,120,230,.35)}
.gallery-card{background:linear-gradient(145deg,#30204a,#1c112e);border:1px solid #68419a;border-radius:16px;padding:.7rem;height:100%}
.gallery-title{font-weight:800;color:#fff;margin:.5rem 0 .15rem;font-size:.92rem}
.gallery-meta{color:#b9abc9;font-size:.75rem;margin-bottom:.45rem}
.footer{color:#9886ad;text-align:center;font-size:.75rem;letter-spacing:.08em;padding-top:2rem}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker">✦ YOUR PHOTO. YOUR IMAGINATION. ✦</div>
  <div class="hero-title">Cartoon <span>Me!</span></div>
  <div class="hero-ribbon">DIGITAL ART LAB</div>
  <div class="hero-note">UPLOAD · CREATE · SAVE · SHARE</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-kicker">EXPLORE THE STYLES</div><div class="section-copy"></div>', unsafe_allow_html=True)


def banner_card(name: str, spec: dict) -> str:
    banner_file = spec.get("banner_image")
    if banner_file:
        image_path = ASSET_DIR / banner_file
        if image_path.exists():
            data_url = _load_asset_data_url(str(image_path), max_side=640)
            image_html = f'<img src="{data_url}" alt="{html.escape(name)}">'
            return f'<div class="marquee-card">{image_html}</div>'
    return ""


banner_items = "".join(banner_card(name, spec) for name, spec in FILTERS.items())
if banner_items:
    st.markdown(f'<div class="marquee-shell"><div class="marquee-track">{banner_items}{banner_items}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="neon-rule"></div><div id="studio"></div><div class="section-kicker">01 / CREATE YOUR ARTWORK</div><div class="section-title">The Filter Studio</div>', unsafe_allow_html=True)

filter_names = list(FILTERS.keys())
for row_start in range(0, len(filter_names), 5):
    row_names = filter_names[row_start : row_start + 5]
    tile_cols = st.columns(5)
    for col, name in zip(tile_cols, row_names):
        spec = FILTERS[name]
        emoji = spec.get("emoji", "🎨")
        tag = spec.get("tag", "FILTER")
        with col:
            is_selected = st.session_state.selected_filter == name
            card_file = spec.get("card_image")
            image_path = (ASSET_DIR / card_file) if card_file else None
            if image_path and image_path.exists():
                data_url = _load_asset_data_url(str(image_path), max_side=520)
                image_html = (
                    f'<img class="tile-image" '
                    f'src="{data_url}" '
                    f'alt="{html.escape(name)}">'
                )
            else:
                image_html = f'<div class="tile-fallback">{emoji}</div>'

            selected_border = "3px solid #e8ff00" if is_selected else "1px solid #68419a"
            tile_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
            <meta charset="utf-8">
            <style>
                * {{ box-sizing: border-box; }}
                html, body {{
                    margin: 0;
                    padding: 0;
                    width: 100%;
                    height: 100%;
                    overflow: hidden;
                    background: transparent;
                    font-family: Arial, sans-serif;
                }}
                .filter-tile {{
                    position: relative;
                    width: 100%;
                    height: 300px;
                    overflow: hidden;
                    border-radius: 20px;
                    border: {selected_border};
                    background: linear-gradient(145deg, #3c1e66, #1a0c2e);
                }}
                .tile-image {{
                    position: absolute;
                    inset: 0;
                    width: 100%;
                    height: 100%;
                    object-fit: cover;
                    display: block;
                }}
                .tile-overlay {{
                    position: absolute;
                    inset: 0;
                    background: linear-gradient(
                        to top,
                        rgba(16, 9, 31, .96) 0%,
                        rgba(16, 9, 31, .48) 38%,
                        rgba(16, 9, 31, .04) 100%
                    );
                }}
                .tile-content {{
                    position: absolute;
                    z-index: 2;
                    left: 6px;
                    right: 6px;
                    bottom: 18px;
                    text-align: center;
                    color: #ffffff;
                }}
                .tile-name {{
                    font-size: 22px;
                    line-height: 1.25;
                    font-weight: 800;
                    margin-bottom: 7px;
                }}
                .tile-tag {{
                    color: #d8c9e7;
                    font-size: 13px;
                    letter-spacing: 2px;
                    font-weight: 600;
                }}
                .tile-fallback {{
                    position: absolute;
                    inset: 0;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 64px;
                    background: radial-gradient(circle at 30% 25%, rgba(237, 69, 200, .35), rgba(16, 9, 31, .9));
                }}
            </style>
            </head>
            <body>
                <div class="filter-tile">
                    {image_html}
                    <div class="tile-overlay"></div>
                    <div class="tile-content">
                        <div class="tile-name">{html.escape(name)}</div>
                        <div class="tile-tag">{html.escape(tag)}</div>
                    </div>
                </div>
            </body>
            </html>
            """
            tile_b64 = base64.b64encode(tile_html.encode("utf-8")).decode("ascii")
            st.iframe(f"data:text/html;base64,{tile_b64}", height=306)
            if st.button("Choose", key=f"choose_{name}", width="stretch"):
                st.session_state.selected_filter = name
                st.rerun()

selected = st.session_state.selected_filter
selected_spec = FILTERS[selected]
description = selected_spec["description"]
st.markdown("<div class='anchor-gap'></div>", unsafe_allow_html=True)

settings_col, original_col, result_col = st.columns([.88, 1.15, 1.15], gap="medium")

with settings_col:
    st.markdown('<div class="panel-heading">✦ Your settings</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="muted" style="margin-bottom:.65rem;">{html.escape(description)}</div>', unsafe_allow_html=True)
    intensity = st.slider(
        "Filter intensity",
        min_value=0,
        max_value=100,
        key="widget_intensity",
    )
    st.session_state.intensity_value = int(intensity)

    live_update = st.checkbox(
        "Live update",
        value=True,
        key="live_update_toggle",
        help="Automatically render the preview whenever you adjust a slider.",
    )

    cur_mix_preview = st.session_state.mix_settings[selected]
    if cur_mix_preview.get("mix_filter", "None") != "None" and int(cur_mix_preview.get("mix_amount", 0)) > 0:
        st.markdown(
            f'<div style="background:rgba(155,77,255,.18);border:1px solid #b45cff;border-radius:10px;'
            f'padding:.4rem .65rem;margin:.25rem 0 .55rem;font-size:.82rem;color:#f3e8ff;">'
            f'🎲 <strong>Mix active:</strong> {html.escape(selected)} × {html.escape(cur_mix_preview["mix_filter"])} '
            f'({int(cur_mix_preview["mix_amount"])}% · {html.escape(cur_mix_preview["mix_mode"])})</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Advanced settings", expanded=False):
        current_params = dict(st.session_state.filter_params[selected])
        # Read live widget values before rendering Preset so the Preset box stays honest
        live_widget_vals = dict(current_params)
        for param in list(selected_spec.get("params", [])) + list(POST_PARAMS):
            pkey = param["key"]
            wkey = f"widget_param_{selected}_{pkey}"
            if wkey in st.session_state:
                live_widget_vals[pkey] = st.session_state[wkey]

        presets = selected_spec.get("presets", {})
        if presets:
            preset_options = ["Default", "Subtle", "Strong", "Custom"]
            preset_key = f"preset_choice_{selected}"
            st.session_state[preset_key] = _detect_matching_preset(selected, live_widget_vals)
            st.selectbox(
                "Preset",
                options=preset_options,
                key=preset_key,
                on_change=_apply_preset_callback,
                args=(selected,),
                help="Quickly apply Subtle, Default, or Strong parameter values.",
            )

        for param in selected_spec.get("params", []):
            pkey = param["key"]
            wkey = f"widget_param_{selected}_{pkey}"
            if wkey not in st.session_state:
                st.session_state[wkey] = current_params.get(pkey, param["default"])

            if param["type"] == "checkbox":
                val = st.checkbox(
                    param["label"],
                    key=wkey,
                    help=param.get("help", ""),
                )
            else:
                val = st.slider(
                    param["label"],
                    min_value=param["min"],
                    max_value=param["max"],
                    step=param["step"],
                    key=wkey,
                    help=param.get("help", ""),
                )
            current_params[pkey] = val

        st.markdown("---")
        st.caption("Tone & Detail (post-filter)")
        for param in POST_PARAMS:
            pkey = param["key"]
            wkey = f"widget_param_{selected}_{pkey}"
            if wkey not in st.session_state:
                st.session_state[wkey] = current_params.get(pkey, param["default"])
            current_params[pkey] = st.slider(
                param["label"],
                min_value=param["min"],
                max_value=param["max"],
                step=param["step"],
                key=wkey,
                help=param.get("help", ""),
            )

        st.session_state.filter_params[selected] = current_params

        st.markdown("---")
        st.caption("Mix Effect (combine 2nd filter)")
        mix_cfg = dict(st.session_state.mix_settings[selected])
        mix_f_key = f"widget_mix_filter_{selected}"
        mix_a_key = f"widget_mix_amount_{selected}"
        mix_m_key = f"widget_mix_mode_{selected}"
        if mix_f_key not in st.session_state:
            st.session_state[mix_f_key] = mix_cfg.get("mix_filter", "None")
        if mix_a_key not in st.session_state:
            st.session_state[mix_a_key] = int(mix_cfg.get("mix_amount", 45))
        if mix_m_key not in st.session_state:
            st.session_state[mix_m_key] = mix_cfg.get("mix_mode", "Layer")

        mix_options = ["None"] + list(FILTERS.keys())
        chosen_mix = st.selectbox(
            "Mix with filter",
            options=mix_options,
            key=mix_f_key,
            help="Blend or stack a second artistic filter with your current effect.",
        )
        if chosen_mix != "None":
            chosen_amt = st.slider(
                "Mix strength (%)",
                min_value=0,
                max_value=100,
                step=5,
                key=mix_a_key,
                help="How strongly the second filter influences the artwork.",
            )
            chosen_mode = st.selectbox(
                "Mix mode",
                options=["Layer", "Blend"],
                key=mix_m_key,
                help="Layer runs the 2nd filter on top of the 1st; Blend mixes both outputs side-by-side.",
            )
        else:
            chosen_amt = st.session_state[mix_a_key]
            chosen_mode = st.session_state[mix_m_key]

        st.session_state.mix_settings[selected] = {
            "mix_filter": chosen_mix,
            "mix_amount": int(chosen_amt),
            "mix_mode": chosen_mode,
        }

        st.button(
            "Reset to defaults",
            key=f"reset_defaults_{selected}",
            on_click=_reset_defaults_callback,
            args=(selected,),
            width="stretch",
        )

    uploaded = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"], key="main_upload")

active_image_hash = None
active_image_entry = None
upload_error = None

if uploaded is not None:
    try:
        raw_bytes = uploaded.getvalue()
        img_hash = compute_image_hash(raw_bytes)
        if img_hash != st.session_state.current_image_hash:
            full_arr = decode_uploaded_image(raw_bytes)
            preview_arr = make_preview_copy(full_arr, max_side=1000)
            orig_h, orig_w = full_arr.shape[:2]
            prev_h, prev_w = preview_arr.shape[:2]
            st.session_state.decoded_images = {
                img_hash: {
                    "full": full_arr,
                    "preview": preview_arr,
                    "orig_size": (orig_w, orig_h),
                    "prev_size": (prev_w, prev_h),
                }
            }
            st.session_state.current_image_hash = img_hash
            st.session_state.preview_cache = {}
            st.session_state.fullres_cache = {}
            st.session_state.tray_entries = handle_new_image(
                st.session_state.tray_entries, session_dir, img_hash
            )
        active_image_hash = img_hash
        active_image_entry = st.session_state.decoded_images.get(img_hash)
    except ValueError as err:
        upload_error = str(err)
    except Exception:
        upload_error = "Could not read this image. Please upload a valid JPG or PNG photo."

if upload_error:
    st.error(upload_error)

with original_col:
    st.markdown('<div class="panel-heading">◉ Original photo</div>', unsafe_allow_html=True)
    if active_image_entry is not None:
        orig_w, orig_h = active_image_entry["orig_size"]
        prev_w, prev_h = active_image_entry["prev_size"]
        st.markdown(
            f'<div class="muted" style="min-height:2.4rem;display:flex;align-items:center;">'
            f'Unedited source · {orig_w}×{orig_h} px</div>',
            unsafe_allow_html=True,
        )
        st.image(active_image_entry["preview"], width="stretch")
        st.caption(f"Preview size: {prev_w}×{prev_h} px")
    else:
        st.info("Upload a photo to preview it here.")

active_mix = dict(st.session_state.mix_settings[selected])
is_mixed = active_mix.get("mix_filter", "None") != "None" and int(active_mix.get("mix_amount", 0)) > 0

act_col1, act_col2, act_col3, _ = st.columns([1.0, 1.0, 0.85, 0.95], gap="small")
with act_col1:
    apply_clicked = st.button(
        f"✦ Apply {selected}",
        type="primary",
        width="stretch",
        disabled=active_image_entry is None,
    )
with act_col2:
    st.button(
        "🎲 Mix Effect",
        key="mix_effect_btn",
        on_click=_mix_effect_callback,
        width="stretch",
        help="For fun: mash up two filters with creative settings in one click!",
    )
with act_col3:
    if is_mixed:
        st.button(
            "✕ Clear mix",
            key="clear_mix_btn",
            on_click=_clear_mix_callback,
            args=(selected,),
            width="stretch",
            help="Return to single-filter mode.",
        )

current_params = dict(st.session_state.filter_params[selected])
render_params = dict(current_params)
if is_mixed:
    render_params["mix_filter"] = active_mix["mix_filter"]
    render_params["mix_amount"] = int(active_mix["mix_amount"])
    render_params["mix_mode"] = active_mix["mix_mode"]

result_preview = None
result_elapsed = None
filter_warning = None
filter_error = None

if active_image_entry is not None and active_image_hash is not None:
    frozen_params = tuple(sorted(render_params.items()))
    cache_key = (active_image_hash, selected, int(intensity), frozen_params)
    if apply_clicked:
        st.session_state.preview_cache.pop(cache_key, None)

    should_render = live_update or apply_clicked or (cache_key in st.session_state.preview_cache)
    if should_render:
        if cache_key in st.session_state.preview_cache:
            result_preview, result_elapsed = st.session_state.preview_cache[cache_key]
        else:
            try:
                spinner_label = (
                    f"Mixing {selected} × {active_mix['mix_filter']}..."
                    if is_mixed
                    else f"Applying {selected}..."
                )
                with st.spinner(spinner_label):
                    t0 = time.perf_counter()
                    result_preview = run_filter(
                        selected,
                        active_image_entry["preview"],
                        intensity=int(intensity),
                        params=render_params,
                    )
                    result_elapsed = time.perf_counter() - t0
                st.session_state.preview_cache[cache_key] = (result_preview, result_elapsed)
                st.session_state.tray_entries, _ = save_entry(
                    st.session_state.tray_entries,
                    session_dir=session_dir,
                    image_hash=active_image_hash,
                    filter_name=selected,
                    intensity=int(intensity),
                    params=render_params,
                    preview_image=result_preview,
                    processing_time=result_elapsed,
                )
            except (ImportError, AttributeError):
                filter_warning = f"{selected} is not ready yet. Its developer needs to finish the filter module."
            except Exception as error:
                filter_error = f"Could not apply {selected}: {error}"

with result_col:
    result_heading = (
        f"{selected} × {active_mix['mix_filter']}"
        if is_mixed
        else selected
    )
    st.markdown(f'<div class="panel-heading">✦ {html.escape(result_heading)} result</div>', unsafe_allow_html=True)
    if filter_warning:
        st.warning(filter_warning)
    elif filter_error:
        st.error(filter_error)
    elif result_preview is not None:
        orig_w, orig_h = active_image_entry["orig_size"]
        prev_w, prev_h = active_image_entry["prev_size"]
        cmp_col1, cmp_col2 = st.columns([1.15, 1.0], vertical_alignment="center")
        with cmp_col1:
            compare_on = st.checkbox(
                "Compare before / after",
                value=False,
                key="compare_split_toggle",
                help="Toggle an interactive split line directly on the image. Drag the handle left or right to compare.",
            )
        with cmp_col2:
            if compare_on:
                st.markdown(
                    '<div class="muted" style="text-align:right;font-size:.78rem;">↔ Drag the bar on the image</div>',
                    unsafe_allow_html=True,
                )

        if compare_on:
            compare_html = make_interactive_compare_html(
                active_image_entry["preview"],
                result_preview,
                initial_percent=50,
            )
            st.iframe(compare_html, width="stretch", height="content")
        else:
            st.image(result_preview, width="stretch")
        st.caption(
            f"Preview {max(prev_w, prev_h)} px, full resolution is used for download · "
            f"Done in {result_elapsed:.2f} s · Original {orig_w}×{orig_h} px"
        )
    elif active_image_entry is not None:
        st.info("Live update is off. Click Apply to render with the current settings.")
    else:
        st.info("Upload a photo to see your filtered result automatically.")

if result_preview is not None and active_image_hash is not None:
    dl_col1, dl_col2, dl_col3 = st.columns([1.2, 0.8, 1.0], gap="medium", vertical_alignment="bottom")
    with dl_col2:
        dl_format = st.selectbox("Format", ["PNG", "JPG"], key="download_format")
    with dl_col3:
        if dl_format == "JPG":
            dl_quality = st.slider("JPG quality", min_value=50, max_value=100, value=92, key="download_quality")
        else:
            dl_quality = 92
    with dl_col1:
        ext = "jpg" if dl_format == "JPG" else "png"
        mime = "image/jpeg" if dl_format == "JPG" else "image/png"
        slug = selected.lower().replace(" ", "_")
        if is_mixed:
            mix_slug = active_mix["mix_filter"].lower().replace(" ", "_")
            slug = f"{slug}_x_{mix_slug}"
        st.download_button(
            "↓ Download current artwork",
            data=lambda h=active_image_hash, f=selected, i=int(intensity), p=dict(render_params), fmt=dl_format, q=int(dl_quality): _get_fullres_download_bytes(
                h, f, i, p, fmt, q
            ),
            file_name=f"cartoon_me_{slug}.{ext}",
            mime=mime,
            on_click="ignore",
            key="download_current_artwork",
            width="stretch",
        )

st.markdown(
    '<div class="neon-rule"></div><div class="section-kicker">02 / YOUR CREATIONS</div>'
    '<div class="section-title">🗂️ Result Tray</div>'
    '<div class="section-copy">Every distinct result is cached here so you can compare, pin, reload settings, or download at full resolution.</div>',
    unsafe_allow_html=True,
)

tray_entries = st.session_state.tray_entries
if tray_entries:
    pinned_count = sum(1 for e in tray_entries if e.get("pinned", False))
    tray_filter_options = ["All", "Pinned only"] + sorted({e["filter_name"] for e in tray_entries})
    top_left, top_mid, top_right = st.columns([2, 1.2, 1], vertical_alignment="center")
    with top_left:
        st.markdown(
            f'<div class="muted">{len(tray_entries)} result(s) saved in tray · {pinned_count} pinned.</div>',
            unsafe_allow_html=True,
        )
    with top_mid:
        tray_view = st.selectbox(
            "Filter tray",
            options=tray_filter_options,
            key="tray_view_filter",
            label_visibility="collapsed",
        )
    with top_right:
        if st.button("Clear tray", key="clear_tray_btn", width="stretch"):
            if pinned_count > 0:
                st.session_state.tray_entries = clear_tray(tray_entries, include_pinned=False)
                st.session_state.confirm_clear_pinned = True
            else:
                st.session_state.tray_entries = clear_tray(tray_entries, include_pinned=True)
                st.session_state.confirm_clear_pinned = False
            st.rerun()

    if tray_view == "Pinned only":
        visible_entries = [e for e in tray_entries if e.get("pinned", False)]
    elif tray_view != "All":
        visible_entries = [e for e in tray_entries if e["filter_name"] == tray_view]
    else:
        visible_entries = tray_entries

    if st.session_state.confirm_clear_pinned and any(e.get("pinned", False) for e in st.session_state.tray_entries):
        warn_col, yes_col, no_col = st.columns([3, 1, 1])
        with warn_col:
            st.info("Pinned entries were kept. Also delete pinned entries?")
        with yes_col:
            if st.button("Delete pinned too", key="confirm_clear_yes", width="stretch"):
                st.session_state.tray_entries = clear_tray(st.session_state.tray_entries, include_pinned=True)
                st.session_state.confirm_clear_pinned = False
                st.rerun()
        with no_col:
            if st.button("Keep pinned", key="confirm_clear_no", width="stretch"):
                st.session_state.confirm_clear_pinned = False
                st.rerun()

    if not visible_entries:
        st.info(f"No tray entries match '{tray_view}'.")

    for row_start in range(0, len(visible_entries), 6):
        row_items = visible_entries[row_start : row_start + 6]
        tray_cols = st.columns(6, gap="small")
        for col, entry in zip(tray_cols, row_items):
            entry_id = entry["id"]
            with col:
                st.markdown('<div class="gallery-card">', unsafe_allow_html=True)
                thumb_path = Path(entry["thumb_path"])
                if thumb_path.is_file():
                    st.image(str(thumb_path), width="stretch")
                pin_badge = "📌 " if entry.get("pinned", False) else ""
                emoji_badge = FILTERS.get(entry["filter_name"], {}).get("emoji", "")
                entry_params = entry.get("params", {})
                mix_label = (
                    f'{entry["filter_name"]} × {entry_params["mix_filter"]}'
                    if entry_params.get("mix_filter") and entry_params.get("mix_filter") != "None"
                    else entry["filter_name"]
                )
                st.markdown(
                    f'<div class="gallery-title">{pin_badge}{emoji_badge} {html.escape(mix_label)}</div>'
                    f'<div class="gallery-meta">Intensity {entry["intensity"]}% · {entry["processing_time"]:.2f} s</div>',
                    unsafe_allow_html=True,
                )

                pin_val = st.toggle(
                    "📌 Pin",
                    value=bool(entry.get("pinned", False)),
                    key=f"tray_pin_{entry_id}",
                )
                if pin_val != bool(entry.get("pinned", False)):
                    st.session_state.tray_entries = toggle_pin(
                        st.session_state.tray_entries, entry_id, pinned=pin_val
                    )

                b1, b2, b3 = st.columns(3, gap="small")
                with b1:
                    if st.button("Load", key=f"tray_load_{entry_id}", width="stretch", help="Restore filter and slider settings"):
                        f_name, f_int, f_params = restore_entry_settings(entry)
                        if f_name in FILTERS:
                            mix_f = f_params.pop("mix_filter", "None")
                            mix_a = int(f_params.pop("mix_amount", 45))
                            mix_m = str(f_params.pop("mix_mode", "Layer"))
                            st.session_state.selected_filter = f_name
                            st.session_state.intensity_value = f_int
                            st.session_state.widget_intensity = f_int
                            merged = get_default_params(f_name)
                            merged.update(f_params)
                            st.session_state.filter_params[f_name] = merged
                            _sync_widget_params_for(f_name, merged)
                            mix_cfg = {"mix_filter": mix_f, "mix_amount": mix_a, "mix_mode": mix_m}
                            st.session_state.mix_settings[f_name] = mix_cfg
                            _sync_widget_mix_for(f_name, mix_cfg)
                            st.session_state[f"preset_choice_{f_name}"] = _detect_matching_preset(f_name, merged)
                            st.rerun()
                with b2:
                    dl_fmt_tray = st.session_state.get("download_format", "PNG")
                    dl_q_tray = st.session_state.get("download_quality", 92)
                    ext_t = "jpg" if dl_fmt_tray == "JPG" else "png"
                    mime_t = "image/jpeg" if dl_fmt_tray == "JPG" else "image/png"
                    slug_t = entry["filter_name"].lower().replace(" ", "_")
                    st.download_button(
                        "↓",
                        data=lambda e=entry, fmt=dl_fmt_tray, q=int(dl_q_tray): _get_fullres_download_bytes(
                            e["image_hash"],
                            e["filter_name"],
                            e["intensity"],
                            e.get("params", {}),
                            fmt,
                            q,
                            fallback_preview_path=e.get("preview_path"),
                        ),
                        file_name=f"cartoon_me_{slug_t}_{entry_id[:6]}.{ext_t}",
                        mime=mime_t,
                        on_click="ignore",
                        key=f"tray_dl_{entry_id}",
                        width="stretch",
                        help="Download full-resolution image",
                    )
                with b3:
                    if st.button("🗑", key=f"tray_del_{entry_id}", width="stretch", help="Delete from tray"):
                        st.session_state.tray_entries = delete_entry(
                            st.session_state.tray_entries, entry_id
                        )
                        st.rerun()

                st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("Your Result Tray is waiting for its first artwork.")

st.markdown('<div class="neon-rule"></div><div class="footer">CARTOON ME! · DIGITAL ART LAB · MADE TO CREATE</div>', unsafe_allow_html=True)
