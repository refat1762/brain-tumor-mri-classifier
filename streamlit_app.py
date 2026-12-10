import itertools
import json
import os

import streamlit as st
import torch
from PIL import Image

# Model download link: normally set in Streamlit "Secrets" (MODEL_URL = "...").
# Alternatively paste the link between the quotes here.
MODEL_URL = ""
if MODEL_URL:
    os.environ.setdefault("MODEL_URL", MODEL_URL)
try:
    if "MODEL_URL" in st.secrets:
        os.environ.setdefault("MODEL_URL", st.secrets["MODEL_URL"])
except Exception:
    pass

from model import VARIANT_PATH, VARIANTS, build_model, preprocess  # noqa: E402

LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary tumor",
}
IMG_TYPES = ["jpg", "jpeg", "png"]

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠")


@st.cache_resource(show_spinner="Loading model (the first start can take a few minutes)...")
def load():
    torch.set_num_threads(2)
    return build_model()


model, CLASSES, SIZE = load()

st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Hybrid ConvNeXtV2-Tiny + ViT-Base cross-attention model")
st.warning("For education and research only. This is not a medical device and not a diagnosis.")

if not os.path.exists(VARIANT_PATH):
    st.info("Setup not finished yet: open the **Model check** tab once (see the setup guide).")

tab_main, tab_check = st.tabs(["Classifier", "Model check (one-time setup)"])

with tab_main:
    file = st.file_uploader("Upload a brain MRI image", type=IMG_TYPES, key="main_upload")
    if file is not None:
        image = Image.open(file)
        st.image(image, caption="Uploaded image", width=320)
        with st.spinner("Analyzing..."):
            with torch.no_grad():
                probs = torch.softmax(model(preprocess(image, SIZE)), dim=1)[0].tolist()
        ranked = sorted(zip(CLASSES, probs), key=lambda t: -t[1])
        top, conf = ranked[0]
        st.subheader(f"Prediction: {LABELS.get(top, top)} ({conf * 100:.1f}%)")
        for name, p in ranked:
            st.write(f"{LABELS.get(name, name)}: {p * 100:.1f}%")
            st.progress(float(p))

with tab_check:
    st.write(
        "The checkpoint stores weights only, so this step finds the right way to wire the "
        "model together. Upload **3-10 test images for each class** (from your dataset's "
        "Testing folder), then press the button."
    )
    uploads = {
        c: st.file_uploader(f"{LABELS.get(c, c)} images", type=IMG_TYPES,
                            accept_multiple_files=True, key=f"chk_{c}")
        for c in CLASSES
    }
    if st.button("Run check"):
        if any(len(uploads[c]) == 0 for c in CLASSES):
            st.error("Please upload at least a few images for every class.")
        else:
            items = [(Image.open(f), ci) for ci, c in enumerate(CLASSES) for f in uploads[c]]
            with st.spinner(f"Testing {len(items)} images..."):
                with torch.no_grad():
                    parts = [[], [], [], []]
                    for i in range(0, len(items), 8):
                        x = torch.cat([preprocess(im, SIZE) for im, _ in items[i:i + 8]])
                        for k, t in enumerate(model.extract(x)):
                            parts[k].append(t)
                    feats = tuple(torch.cat(p) for p in parts)
                    y = torch.tensor([lab for _, lab in items])
                    results = []
                    for variant, heads, act, proj_act in itertools.product(
                        VARIANTS, (8, 4), ("gelu", "relu"), (True, False)
                    ):
                        model.configure(variant, heads, act, proj_act)
                        acc = (model.head(feats).argmax(1) == y).float().mean().item()
                        results.append((acc, dict(variant=variant, heads=heads, act=act,
                                                  proj_act=proj_act)))
            results.sort(key=lambda r: -r[0])
            best_acc, best = results[0]
            model.configure(**best)
            st.write("Top results:")
            for acc, s in results[:5]:
                st.write(f"{acc * 100:.1f}%  -  {s}")
            if best_acc >= 0.90:
                st.success(
                    f"Best setting reached {best_acc * 100:.1f}% and is now active. "
                    "To make it permanent, create a file named model_variant.json on GitHub "
                    "with exactly this content:"
                )
                st.code(json.dumps(best, indent=2), language="json")
            else:
                st.error(
                    f"Best accuracy is only {best_acc * 100:.1f}%, so the wiring differs from my "
                    "guess. Send the model class from your training notebook to get it fixed."
                )
