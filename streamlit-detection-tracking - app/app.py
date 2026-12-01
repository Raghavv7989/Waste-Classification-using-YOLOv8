from collections import Counter

import PIL
import pandas as pd
import streamlit as st

import settings
import helper

# Setting page layout
st.set_page_config(
    page_title="Waste Classification using Grounding DINO & ViT",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Main page heading
st.title("♻️ Waste Classification using Grounding DINO & ViT")

# Sidebar - Model Configuration
st.sidebar.header("ML Model Config")

st.sidebar.radio("Select Task", ["Detection"])

MODEL_CHOICES = {
    "Grounding DINO + ViT (2-Stage Auto-Accurate)": ("grounding_dino", 22),
    "YOLO-World v2 (yolov8m-worldv2.pt)": ("yolo_world", 25),
    "Legacy Custom YOLOv8 (best.pt)": ("legacy_yolo", 40),
}

selected_model_label = st.sidebar.selectbox(
    "Select Model",
    list(MODEL_CHOICES.keys()),
    index=0,
)
model_key, default_conf = MODEL_CHOICES[selected_model_label]

auto_adaptive = True
confidence = default_conf / 100.0

if model_key == "grounding_dino":
    auto_adaptive = st.sidebar.toggle(
        "Auto-Adaptive Confidence (Recommended)",
        value=True,
        help="Automatically calibrates the confidence cutoff per image so dense scenes keep overlapping objects while clean images filter noise.",
    )
    if not auto_adaptive:
        confidence = (
            float(
                st.sidebar.slider(
                    "Manual Confidence Threshold (%)",
                    min_value=15,
                    max_value=80,
                    value=default_conf,
                    key="gd_manual_conf",
                )
            )
            / 100.0
        )
else:
    confidence = (
        float(
            st.sidebar.slider(
                "Select Model Confidence (%)",
                min_value=10,
                max_value=100,
                value=default_conf,
                key=f"confidence_slider_{model_key}",
            )
        )
        / 100.0
    )

sidebar_device_placeholder = st.sidebar.empty()
sidebar_threshold_placeholder = st.sidebar.empty()

if model_key == "grounding_dino":
    with st.sidebar.expander("Grounding DINO Prompts & Pipeline", expanded=False):
        st.caption(f"Prompt: `{settings.GROUNDING_DINO_PROMPT}`")
        st.caption("Stage 2 Verifier: `watersplash/waste-classification` (ViT)")
elif model_key == "yolo_world":
    with st.sidebar.expander("YOLO-World v2 Target Classes", expanded=False):
        st.write(", ".join(settings.YOLO_WORLD_CLASSES))

# Load selected model(s)
gd_processor = None
gd_model = None
vit_classifier = None
yolo_model = None
active_device = helper.get_device()

if model_key == "grounding_dino":
    try:
        gd_processor, gd_model, active_device = helper.load_grounding_dino()
        vit_classifier = helper.load_vit_classifier()
    except Exception as ex:
        st.error("Unable to load Grounding DINO + ViT pipeline.")
        st.error(ex)
elif model_key == "yolo_world":
    try:
        yolo_model = helper.load_model(str(settings.YOLO_WORLD_MODEL), is_yolo_world=True)
    except Exception as ex:
        st.error(f"Unable to load model. Check the specified path: {settings.YOLO_WORLD_MODEL}")
        st.error(ex)
else:
    try:
        yolo_model = helper.load_model(str(settings.DETECTION_MODEL), is_yolo_world=False)
    except Exception as ex:
        st.error(f"Unable to load model. Check the specified path: {settings.DETECTION_MODEL}")
        st.error(ex)

nms_label = "Smart Nested NMS (0.50)" if model_key == "grounding_dino" else "IoU NMS: 0.45"
sidebar_device_placeholder.caption(f"Active Compute Device: `{active_device.upper()}` | `{nms_label}`")

st.sidebar.header("Image/Video Config")
source_radio = st.sidebar.radio("Select Source", settings.SOURCES_LIST)

if source_radio == settings.IMAGE:
    source_img = st.sidebar.file_uploader(
        "Choose an image...", type=("jpg", "jpeg", "png", "bmp", "webp")
    )

    detect_tab_title = (
        "Object Detection (2-Stage Grounding DINO + ViT)"
        if model_key == "grounding_dino"
        else f"Object Detection ({selected_model_label.split(' (')[0]})"
    )
    tab_detect, tab_vit = st.tabs(
        [
            detect_tab_title,
            "Deep Classification Mode (Vision Transformer - ViT)",
        ]
    )

    active_image = None
    if source_img is not None:
        try:
            active_image = PIL.Image.open(source_img).convert("RGB")
        except Exception as ex:
            st.error("Error occurred while opening the uploaded image.")
            st.error(ex)

    with tab_detect:
        col1, col2 = st.columns(2)

        with col1:
            if source_img is None:
                st.image(
                    str(settings.DEFAULT_IMAGE),
                    caption="Default Sample Image",
                    width="stretch",
                )
            elif active_image is not None:
                st.image(
                    active_image,
                    caption="Uploaded Image",
                    width="stretch",
                )

        with col2:
            if source_img is None:
                st.image(
                    str(settings.DEFAULT_DETECT_IMAGE),
                    caption="Sample Detected Image",
                    width="stretch",
                )
            elif active_image is not None:
                detect_btn = st.sidebar.button("Detect Objects", type="primary")

                if (
                    "last_img_name" not in st.session_state
                    or st.session_state["last_img_name"] != source_img.name
                ):
                    st.session_state["last_img_name"] = source_img.name
                    st.session_state["should_detect"] = True

                if detect_btn:
                    st.session_state["should_detect"] = True

                if st.session_state.get("should_detect", False):
                    if model_key == "grounding_dino" and gd_model is not None and vit_classifier is not None:
                        with st.spinner(
                            f"Running 2-Stage Grounding DINO + ViT pipeline on `{active_device.upper()}`..."
                        ):
                            pipeline_out = helper.run_two_stage_pipeline(
                                image=active_image,
                                processor=gd_processor,
                                dino_model=gd_model,
                                device=active_device,
                                vit_classifier=vit_classifier,
                                auto_adaptive=auto_adaptive,
                                manual_threshold=confidence,
                            )

                        detections = pipeline_out["detections"]
                        applied_thresh = pipeline_out["applied_threshold"]
                        used_device = pipeline_out["device_used"]

                        sidebar_device_placeholder.caption(
                            f"Active Compute Device: `{used_device.upper()}` | `{nms_label}`"
                        )
                        if auto_adaptive:
                            sidebar_threshold_placeholder.metric(
                                label="Auto-Adaptive Threshold",
                                value=f"{applied_thresh:.1%}",
                                delta=f"{len(detections)} kept / {pipeline_out['candidate_count']} raw",
                            )

                        annotated_img = helper.draw_annotated_boxes(active_image, detections)
                        st.image(
                            annotated_img,
                            caption=f"Detected Image ({len(detections)} object(s) verified)",
                            width="stretch",
                        )

                        if not detections:
                            st.warning(
                                f"No objects remained above confidence {applied_thresh:.1%}. "
                                "Try disabling Auto-Adaptive Confidence and lowering the manual slider to 15%."
                            )
                        else:
                            st.success(
                                f"Detected & verified **{len(detections)}** waste object(s) "
                                f"(threshold: `{applied_thresh:.1%}`)."
                            )

                    elif yolo_model is not None:
                        with st.spinner(f"Running {selected_model_label} on `{active_device.upper()}`..."):
                            res = yolo_model.predict(
                                active_image,
                                conf=confidence,
                                iou=0.45,
                                device=active_device,
                                verbose=False,
                            )
                        boxes = res[0].boxes
                        res_plotted = res[0].plot()[:, :, ::-1]
                        st.image(
                            res_plotted,
                            caption=f"Detected Image ({len(boxes)} detected)",
                            width="stretch",
                        )
                        detections = []
                        for idx, box in enumerate(boxes, start=1):
                            cls_id = int(box.cls[0])
                            raw_label = yolo_model.names.get(cls_id, f"Class {cls_id}")
                            conf_val = float(box.conf[0])
                            category, recyclability = helper.map_waste_label(raw_label)
                            detections.append(
                                {
                                    "id": idx,
                                    "item_name": raw_label.title(),
                                    "category": category,
                                    "recyclability": recyclability,
                                    "confidence": conf_val,
                                    "vit_material": "—",
                                }
                            )
                        applied_thresh = confidence

                        if not detections:
                            st.warning(
                                f"No objects detected with confidence >= {int(confidence * 100)}%.\n\n"
                                "Tip: Switch to **Grounding DINO + ViT (2-Stage Auto-Accurate)** or lower confidence."
                            )
                        else:
                            st.success(
                                f"Detected **{len(detections)}** object(s) at >= {int(confidence * 100)}% confidence."
                            )
                    else:
                        detections = []
                        applied_thresh = confidence

                    # Waste Breakdown Summary & Itemized Table
                    if active_image is not None and st.session_state.get("should_detect", False) and detections:
                        st.divider()
                        st.subheader("Waste Breakdown Summary")

                        cat_counts = Counter(det["category"] for det in detections)
                        summary_items = [
                            ("Total Objects", str(len(detections))),
                            (
                                "Auto Threshold" if (model_key == "grounding_dino" and auto_adaptive) else "Threshold",
                                f"{applied_thresh:.1%}",
                            ),
                        ]
                        for cat_name, cnt in sorted(cat_counts.items(), key=lambda x: (-x[1], x[0])):
                            summary_items.append((cat_name, str(cnt)))

                        # Render clean rows of up to 4 metrics each
                        for start in range(0, len(summary_items), 4):
                            chunk = summary_items[start : start + 4]
                            metric_cols = st.columns(len(chunk))
                            for col, (m_label, m_val) in zip(metric_cols, chunk):
                                col.metric(label=m_label, value=m_val)

                        rows = []
                        for det in detections:
                            row = {
                                "#": det["id"],
                                "Item Name": det["item_name"],
                                "Waste Category": det["category"],
                                "Recyclability Status": det["recyclability"],
                                "Confidence": f"{det['confidence']:.1%}",
                            }
                            if model_key == "grounding_dino":
                                row["Material (ViT)"] = f"{det['vit_material']} ({det['vit_confidence']:.0%})"
                            rows.append(row)

                        st.subheader("Itemized Detection & Recyclability Table")
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_vit:
        st.subheader("Deep Classification Mode (Vision Transformer - ViT)")
        st.caption(
            f"Powered by Hugging Face `{settings.VIT_MODEL_NAME}` (12 waste classes) on `{active_device.upper()}`."
        )

        if active_image is not None:
            vit_image = active_image
            vit_caption = "Uploaded Image for ViT Classification"
        else:
            vit_image = PIL.Image.open(settings.DEFAULT_IMAGE).convert("RGB")
            vit_caption = "Default Sample Image (upload an image in the sidebar to classify your own)"

        vit_col1, vit_col2 = st.columns([1, 1.3])
        with vit_col1:
            st.image(vit_image, caption=vit_caption, width="stretch")

        with vit_col2:
            with st.spinner("Classifying image with Vision Transformer (ViT)..."):
                if vit_classifier is None:
                    vit_classifier = helper.load_vit_classifier()
                predictions = vit_classifier(vit_image, top_k=3)

            st.markdown("#### Top-3 Predicted Waste Categories")
            for idx, pred in enumerate(predictions, start=1):
                raw_label = pred["label"]
                score = float(pred["score"])
                pretty_label = raw_label.replace("-", " ").title()
                st.progress(
                    min(max(score, 0.0), 1.0),
                    text=f"#{idx} {pretty_label} — {score:.1%}",
                    width="stretch",
                )

            top_label = predictions[0]["label"]
            top_score = float(predictions[0]["score"])
            category, status, guidance = settings.VIT_DISPOSAL_GUIDANCE.get(
                top_label,
                (
                    "OTHER",
                    "Check Local Rules",
                    "Consult your local municipal waste guidelines for proper disposal.",
                ),
            )

            st.divider()
            st.markdown(
                f"#### Disposal Guidance: **{top_label.replace('-', ' ').title()}** ({top_score:.1%})"
            )
            st.info(
                f"**Category:** `{category}`  \n"
                f"**Recyclability Status:** {status}  \n"
                f"**Guidance:** {guidance}"
            )

elif source_radio == settings.WEBCAM:
    if model_key == "grounding_dino":
        st.info(
            "Webcam live tracking uses YOLO-World v2 for real-time FPS performance. "
            "Upload an image under **Image** for the 2-Stage Grounding DINO + ViT pipeline."
        )
        webcam_model = helper.load_model(str(settings.YOLO_WORLD_MODEL), is_yolo_world=True)
        helper.play_webcam(confidence, webcam_model)
    elif yolo_model is not None:
        helper.play_webcam(confidence, yolo_model)

else:
    st.error("Please select a valid source type!")
