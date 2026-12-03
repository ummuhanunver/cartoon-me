
import streamlit as st
import numpy as np
from PIL import Image
import importlib
import io

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Cartoon Me!",
    page_icon="🎨",
    layout="wide"
)

# FILTERS
FILTERS = {
    "Cartoon": ("filters.cartoon", "apply_cartoon"),
    "Pencil Sketch": ("filters.sketch", "apply_sketch"),
    "Pixel Art": ("filters.pixel", "apply_pixel"),
    "Watercolor": ("filters.watercolor", "apply_watercolor"),
    "Pop Art": ("filters.pop_art", "apply_pop_art")
}

# HEADER
st.title("🎨 Cartoon Me!")
st.subheader("Creative Photo Filter Studio")
st.write("Upload your photo and transform it into a creative artwork!")

st.divider()

# SIDEBAR SETTINGS
st.sidebar.title("⚙️ Filter Settings")

selected_filter = st.sidebar.selectbox(
    "Choose a filter",
    list(FILTERS.keys())
)

intensity = st.sidebar.slider(
    "Filter Intensity",
    min_value=0,
    max_value=100,
    value=50
)

descriptions = {
    "Cartoon": "Transform your photo into a cartoon.",
    "Pencil Sketch": "Create a pencil drawing effect.",
    "Pixel Art": "Turn your photo into pixel art.",
    "Watercolor": "Create a watercolor painting effect.",
    "Pop Art": "Apply colorful pop art effects."
}

st.sidebar.info(descriptions[selected_filter])

# IMAGE UPLOAD
uploaded_file = st.file_uploader(
    "📷 Upload your photo",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(original_image)

    # Reset old result when a new image is uploaded
    image_key = uploaded_file.name

    if st.session_state.get("image_key") != image_key:
        st.session_state["image_key"] = image_key
        st.session_state.pop("processed_image", None)
        st.session_state.pop("processed_filter", None)

    st.success("Your photo was uploaded successfully!")

    st.divider()

    # IMAGE PREVIEW
    st.subheader("🖼️ Image Preview")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image_array,
            caption="Original Photo",
            use_container_width=True
        )

    with col2:
        if (
            "processed_image" in st.session_state
            and st.session_state.get("processed_filter") == selected_filter
        ):
            st.image(
                st.session_state["processed_image"],
                caption=f"{selected_filter} Result",
                use_container_width=True
            )
        else:
            st.info("Your filtered image will appear here.")

    st.divider()

    # APPLY FILTER
    st.subheader("✨ Apply Your Filter")

    if st.button("Apply Filter", type="primary"):

        module_name, function_name = FILTERS[selected_filter]

        try:
            module = importlib.import_module(module_name)
            filter_function = getattr(module, function_name)

            result = filter_function(
                image_array.copy(),
                intensity=intensity
            )

            if not isinstance(result, np.ndarray):
                raise ValueError("Filter must return a NumPy array.")

            if result.ndim != 3 or result.shape[2] != 3:
                raise ValueError("Filter output must be an RGB image.")

            result = np.clip(result, 0, 255).astype(np.uint8)

            st.session_state["processed_image"] = result
            st.session_state["processed_filter"] = selected_filter

            st.success("Filter applied successfully!")
            st.rerun()

        except (ImportError, AttributeError):
            st.warning(
                f"{selected_filter} is not ready yet. "
                "The filter developer needs to complete this module."
            )

        except Exception as error:
            st.error(f"An error occurred: {error}")

    # DOWNLOAD
    if (
        "processed_image" in st.session_state
        and st.session_state.get("processed_filter") == selected_filter
    ):

        result_image = Image.fromarray(
            st.session_state["processed_image"]
        )

        image_buffer = io.BytesIO()
        result_image.save(image_buffer, format="PNG")

        st.download_button(
            "⬇️ Download Result",
            data=image_buffer.getvalue(),
            file_name="cartoon_me_result.png",
            mime="image/png"
        )

else:
    st.info("Please upload a photo to get started!")

# FOOTER
st.divider()
st.caption("Cartoon Me! | Creative Photo Filter Studio")
