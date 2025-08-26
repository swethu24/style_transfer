import streamlit as st
from PIL import Image
import tempfile
import os

# PyTorch imports
from pytorch_model.model import load_model as load_pytorch_model
from pytorch_model.style_transfer import stylize as stylize_pytorch

# TensorFlow imports
from tensorflow_model.model import load_model as load_tf_model
from tensorflow_model.style_transfer import stylize as stylize_tf

# Title
st.title("🎨 Dual-Framework Style Transfer")

# Sidebar
st.sidebar.header("Settings")
framework = st.sidebar.selectbox("Choose Framework", ["PyTorch", "TensorFlow"])


# Upload images
content_file = st.file_uploader("Upload Content Image", type=["jpg", "jpeg", "png"])
style_file = st.file_uploader("Upload Style Image", type=["jpg", "jpeg", "png"])

# Stylize button
if content_file and style_file and st.button("Apply Style"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_content:
        tmp_content.write(content_file.read())
        content_path = tmp_content.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_style:
        tmp_style.write(style_file.read())
        style_path = tmp_style.name

    st.image(content_path, caption="Content Image", use_column_width=True)
    st.image(style_path, caption="Style Image", use_column_width=True)

    with st.spinner("Stylizing..."):
        if framework == "PyTorch":
            device = "cuda" if use_gpu else "cpu"
            model = load_pytorch_model("pytorch_model/checkpoints/mosaic.pth", device)
            output_image = stylize_pytorch(model, content_path, device)
        else:
            model = load_tf_model()
            output_image = stylize_tf(model, content_path, style_path)

        st.image(output_image, caption="Stylized Image", use_column_width=True)

    # Clean up temp files
    os.remove(content_path)
    os.remove(style_path)
