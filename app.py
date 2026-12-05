import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image
import importlib
import io
import html
import uuid
from datetime import datetime
from textwrap import dedent

st.set_page_config(
    page_title="Cartoon Me! | Digital Art Lab",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

FILTERS = {
    "Cartoon": ("filters.cartoon", "apply_cartoon", "🎨", "ILLUSTRATION", "Turn your photo into a bold cartoon illustration."),
    "Pencil Sketch": ("filters.sketch", "apply_sketch", "✏️", "DRAWING", "Give your photo a hand-drawn pencil look."),
    "Pixel Art": ("filters.pixel", "apply_pixel", "🧩", "RETRO", "Reimagine your photo with retro pixel blocks."),
    "Watercolor": ("filters.watercolor", "apply_watercolor", "💧", "PAINT", "Create a soft watercolor painting effect."),
    "Pop Art": ("filters.pop_art", "apply_pop_art", "⭐", "COMIC", "Add bold colors and comic-book energy."),
}

if "gallery" not in st.session_state:
    st.session_state.gallery = []
if "selected_filter" not in st.session_state:
    st.session_state.selected_filter = "Cartoon"
if "processed_image" not in st.session_state:
    st.session_state.processed_image = None
if "processed_filter" not in st.session_state:
    st.session_state.processed_filter = None
if "image_key" not in st.session_state:
    st.session_state.image_key = None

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
.stButton>button{border-radius:999px!important;min-height:2.85rem;font-weight:800!important;border:1px solid #b45cff!important;background:linear-gradient(100deg,#8b35df,#d83fbd)!important;color:white!important}
.stButton>button:hover{border-color:var(--yellow)!important;box-shadow:0 0 18px rgba(237,69,200,.35)}
[data-testid="stDownloadButton"] button{border-radius:999px!important;min-height:2.7rem;font-weight:800!important;background:transparent!important;color:white!important;border:1px solid #bd54ff!important}
[data-testid="stImage"] img{border-radius:14px;border:1px solid rgba(180,120,230,.35)}
.gallery-card{background:linear-gradient(145deg,#30204a,#1c112e);border:1px solid #68419a;border-radius:16px;padding:.7rem;height:100%}
.gallery-title{font-weight:800;color:#fff;margin:.5rem 0 .15rem}
.gallery-meta{color:#b9abc9;font-size:.72rem;margin-bottom:.5rem}
.footer{color:#9886ad;text-align:center;font-size:.75rem;letter-spacing:.08em;padding-top:2rem}
.filter-tile {
    position: relative;
    height: 300px;
    padding: 0;
    overflow: hidden;
    border-radius: 18px;
    border: 1px solid #68419a;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    background: #26143a;
}

.tile-image {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    margin: 0;
    border-radius: 0;
    z-index: 0;
}

.tile-overlay {
    position: absolute;
    inset: 0;
    z-index: 1;
    background: linear-gradient(
        to top,
        rgba(16, 9, 31, .95),
        rgba(16, 9, 31, .05)
    );
}

.tile-content {
    position: relative;
    z-index: 2;
    padding: 20px 8px;
    text-align: center;
}

.tile-name {
    color: white;
    font-size: 1.1rem;
    font-weight: 800;
}

.tile-tag {
    color: #e0d2ef;
    font-size: .75rem;
    letter-spacing: .12em;
    margin-top: 5px;
}

.filter-tile.selected {
    border: 3px solid var(--yellow);
    box-shadow: 0 0 0 3px rgba(232,255,0,.1);
}
</style>
""", unsafe_allow_html=True)

# HERO / LANDING
st.markdown("""
<div class="hero">
  <div class="kicker">✦ YOUR PHOTO. YOUR IMAGINATION. ✦</div>
  <div class="hero-title">Cartoon <span>Me!</span></div>
  <div class="hero-ribbon">DIGITAL ART LAB</div>
  <div class="hero-note">UPLOAD · CREATE · SAVE · SHARE</div>
</div>
""", unsafe_allow_html=True)

# Animated five-filter banner, duplicated for seamless loop
st.markdown('<div class="section-kicker">EXPLORE THE STYLES</div><div class="section-copy"></div>', unsafe_allow_html=True)
# Each image should be saved in the project's assets folder using these filenames:
# cartoon.png, sketch.png, pixel_art.png, watercolor.png, pop_art.png
from pathlib import Path
import base64

ASSET_DIR = Path(__file__).parent / "assets"
BANNER_IMAGES = {
    "Cartoon": "cartoon1.png",
    "Pencil Sketch": "sketch.png",
    "Pixel Art": "pixel.png",
    "Watercolor": "watercolor1.png",
    "Pop Art": "pop_art.png",
}

def banner_card(name):
    image_path = ASSET_DIR / BANNER_IMAGES[name]
    if image_path.exists():
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        image_url = f"data:image/png;base64,{encoded}"
        image_html = f'<img src="{image_url}" alt="{html.escape(name)}">'
    else:
        image_html = ""
    return f'<div class="marquee-card">{image_html}</div>'

banner_items = "".join(banner_card(name) for name in FILTERS)
st.markdown(f'<div class="marquee-shell"><div class="marquee-track">{banner_items}{banner_items}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="neon-rule"></div><div id="studio"></div><div class="section-kicker">01 / CREATE YOUR ARTWORK</div><div class="section-title">The Filter Studio</div>', unsafe_allow_html=True)

# FILTER SELECTOR
CARD_IMAGES = {
    "Cartoon": "cartoon_card.png",
    "Pencil Sketch": "sketch_card.jpeg",
    "Pixel Art": "pixel_card.jpeg",
    "Watercolor": "watercolor_card.jpeg",
    "Pop Art": "popart_card.jpeg",
}

tile_cols = st.columns(5)

for col, (name, (_, _, emoji, tag, _)) in zip(tile_cols, FILTERS.items()):
    with col:
        selected_class = (
            "selected"
            if st.session_state.selected_filter == name
            else ""
        )

        image_path = ASSET_DIR / CARD_IMAGES[name]

        if image_path.exists():
            encoded = base64.b64encode(
                image_path.read_bytes()
            ).decode("ascii")

            image_html = f'''
                <img class="tile-image"
                src="data:image/jpeg;base64,{encoded}">
            '''
        else:
            image_html = ""

        if image_path.exists():
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            image_html = (
                f'<img class="tile-image" '
                f'src="data:image/jpeg;base64,{encoded}" '
                f'alt="{html.escape(name)}">'
            )
        else:
            image_html = (
                f'<div class="tile-fallback">{emoji}</div>'
            )

        selected_border = (
            "3px solid #e8ff00" if selected_class == "selected"
            else "1px solid #68419a"
        )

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
                background: #26143a;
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

        components.html(tile_html, height=306, scrolling=False)

        if st.button(
            "Choose",
            key=f"choose_{name}",
            use_container_width=True
        ):
            st.session_state.selected_filter = name
            st.session_state.processed_image = None
            st.session_state.processed_filter = None
            st.rerun()

selected = st.session_state.selected_filter
module_name, function_name, emoji, tag, description = FILTERS[selected]
st.markdown("<div class='anchor-gap'></div>", unsafe_allow_html=True)

settings_col, original_col, result_col = st.columns([.88, 1.15, 1.15], gap="medium")
with settings_col:
    st.markdown('<div class="panel-heading">✦ Your settings</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="muted">{html.escape(description)}</div>', unsafe_allow_html=True)
    intensity = st.slider("Filter intensity", min_value=0, max_value=100, value=75)
    uploaded = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"], key="main_upload")

image_array = None
if uploaded is not None:
    try:
        original_image = Image.open(uploaded).convert("RGB")
        image_array = np.array(original_image)
        current_image_key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.image_key != current_image_key:
            st.session_state.image_key = current_image_key
            st.session_state.processed_image = None
            st.session_state.processed_filter = None
    except Exception as error:
        st.error(f"Could not read this image: {error}")

with original_col:
    st.markdown('<div class="panel-heading">◉ Original photo</div>', unsafe_allow_html=True)
    if image_array is not None:
        st.image(image_array, use_container_width=True)
    else:
        st.info("Upload a photo to preview it here.")

with result_col:
    st.markdown(f'<div class="panel-heading">✦ {html.escape(selected)} result</div>', unsafe_allow_html=True)
    if st.session_state.processed_image is not None and st.session_state.processed_filter == selected:
        st.image(st.session_state.processed_image, use_container_width=True)
    else:
        st.info("Your artwork will appear here after you apply the filter.")

action_col, _ = st.columns([1, 2])
with action_col:
    apply_clicked = st.button(f"✦ Apply {selected}", type="primary", use_container_width=True, disabled=image_array is None)

if apply_clicked and image_array is not None:
    try:
        module = importlib.import_module(module_name)
        filter_function = getattr(module, function_name)

        with st.spinner("🎨 AI is creating your artwork..."):
            result = filter_function(
                image_array.copy(),
                intensity=intensity,
            )

            if not isinstance(result, np.ndarray):
                raise ValueError("Filter must return a NumPy array.")

            if result.ndim != 3 or result.shape[2] != 3 or result.shape != image_array.shape:
                raise ValueError(
                    "Filter output must be an RGB image with the same dimensions as the input."
                )

            result = np.clip(result, 0, 255).astype(np.uint8)
            st.session_state.processed_image = result
            st.session_state.processed_filter = selected

            # Save a separate copy in this session's gallery
            gallery_item = {
                "id": str(uuid.uuid4()),
                "name": uploaded.name.rsplit(".", 1)[0],
                "filter": selected,
                "created": datetime.now().strftime("%d %b %Y, %H:%M"),
                "image": result.copy(),
            }
            st.session_state.gallery.insert(0, gallery_item)

        st.success(f"{selected} applied and added to your gallery!")
        st.rerun()

    except (ImportError, AttributeError):
        st.warning(
            f"{selected} is not ready yet. Its developer needs to finish the filter module."
        )
    except Exception as error:
        st.error(f"An error occurred while applying the filter: {error}")

# Download currently displayed result
if st.session_state.processed_image is not None and st.session_state.processed_filter == selected:
    current_buffer = io.BytesIO()
    Image.fromarray(st.session_state.processed_image).save(current_buffer, format="PNG")
    st.download_button(
        "↓ Download current artwork",
        data=current_buffer.getvalue(),
        file_name=f"cartoon_me_{selected.lower().replace(' ', '_')}.png",
        mime="image/png",
    )

# GALLERY
st.markdown('<div class="neon-rule"></div><div class="section-kicker">02 / YOUR CREATIONS</div><div class="section-title">Gallery</div><div class="section-copy">Every artwork you create is collected here.</div>', unsafe_allow_html=True)

gallery = st.session_state.gallery
if gallery:
    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.markdown(f'<div class="muted">{len(gallery)} artwork(s) saved in this session.</div>', unsafe_allow_html=True)
    with top_right:
        if st.button("Clear gallery", use_container_width=True):
            st.session_state.gallery = []
            st.rerun()

    gallery_cols = st.columns(3, gap="medium")
    for index, item in enumerate(gallery):
        with gallery_cols[index % 3]:
            st.markdown('<div class="gallery-card">', unsafe_allow_html=True)
            st.image(item["image"], use_container_width=True)
            st.markdown(f'<div class="gallery-title">{html.escape(item["name"])} · {html.escape(item["filter"])}</div><div class="gallery-meta">{html.escape(item["created"])}</div>', unsafe_allow_html=True)
            download_buffer = io.BytesIO()
            Image.fromarray(item["image"]).save(download_buffer, format="PNG")
            st.download_button(
                "↓ Download",
                data=download_buffer.getvalue(),
                file_name=f"{item['name']}_{item['filter'].lower().replace(' ', '_')}.png",
                mime="image/png",
                key=f"gallery_download_{item['id']}",
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("Your gallery is waiting for its first artwork.")

st.markdown('<div class="neon-rule"></div><div class="footer">CARTOON ME! · DIGITAL ART LAB · MADE TO CREATE</div>', unsafe_allow_html=True)
