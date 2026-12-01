import inspect

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch
from torchvision.ops import nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    pipeline,
)
from ultralytics import YOLO, YOLOWorld

import settings


VIT_TO_STANDARD_CATEGORY = {
    "battery": "E-WASTE",
    "biological": "ORGANIC",
    "brown-glass": "GLASS",
    "green-glass": "GLASS",
    "white-glass": "GLASS",
    "cardboard": "CARDBOARD",
    "metal": "METAL",
    "paper": "PAPER",
    "plastic": "PLASTIC",
    "trash": "TRASH",
    "clothes": "TRASH",
    "shoes": "TRASH",
}


def get_device():
    """Returns the best available compute device ('cuda', 'mps', or 'cpu')."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(model_path, is_yolo_world=False):
    """
    Loads a YOLO or YOLO-World object detection model from the specified model_path.

    Parameters:
        model_path (str | Path): The path to the YOLO model file.
        is_yolo_world (bool): Whether to load as a YOLOWorld open-vocabulary model.

    Returns:
        A YOLO or YOLOWorld object detection model.
    """
    if is_yolo_world:
        model = YOLOWorld(str(model_path))
        model.set_classes(settings.YOLO_WORLD_CLASSES)
    else:
        model = YOLO(str(model_path))
    return model


@st.cache_resource(show_spinner="Loading Vision Transformer (ViT) classifier...")
def load_vit_classifier():
    """Loads and caches the Hugging Face ViT waste classification pipeline."""
    device = get_device()
    try:
        return pipeline("image-classification", model=settings.VIT_MODEL_NAME, device=device)
    except Exception:
        return pipeline("image-classification", model=settings.VIT_MODEL_NAME, device="cpu")


def map_waste_label(label):
    """Maps a raw model class label to (high_level_category, recyclability_status)."""
    if label in settings.WASTE_CATEGORY_MAP:
        return settings.WASTE_CATEGORY_MAP[label]
    lower = label.lower().strip()
    for key, val in settings.WASTE_CATEGORY_MAP.items():
        if key.lower() == lower:
            return val
    return ("OTHER", "Check local disposal guidelines")


@st.cache_resource(show_spinner="Loading Grounding DINO (IDEA-Research/grounding-dino-base)...")
def load_grounding_dino():
    """Loads Grounding DINO and validates Apple Silicon MPS compatibility with a dummy pass."""
    processor = AutoProcessor.from_pretrained(settings.GROUNDING_DINO_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(settings.GROUNDING_DINO_MODEL)
    model.eval()

    device = get_device()
    if device == "mps":
        try:
            dummy_img = Image.new("RGB", (64, 64), color=(128, 128, 128))
            dummy_inputs = processor(images=dummy_img, text="bottle.", return_tensors="pt").to("mps")
            model = model.to("mps")
            with torch.no_grad():
                _ = model(**dummy_inputs)
            return processor, model, "mps"
        except Exception:
            model = model.to("cpu")
            return processor, model, "cpu"

    model = model.to(device)
    return processor, model, device


def compute_adaptive_threshold(scores):
    """
    Computes an image-specific confidence threshold from Stage 1 candidate scores.

    Clean, uncrowded images get a stricter cutoff (~0.32-0.38) to filter background noise,
    while dense/occluded scenes preserve lower-scoring overlapping items (floor 0.18).
    """
    if scores is None or len(scores) == 0:
        return 0.25

    score_vals = sorted([float(s) for s in scores], reverse=True)
    max_score = score_vals[0]
    base_adaptive = max(0.18, min(0.38, max_score * 0.48))

    # For dense multi-object scenes (many candidates above base recall), check the 75th percentile
    # gap so we don't accidentally clip valid occluded objects just because one container scored high.
    if len(score_vals) >= 6:
        q75 = float(np.percentile(score_vals, 75))
        dense_cap = max(0.18, min(base_adaptive, q75 * 0.72))
        return round(dense_cap, 3)

    return round(base_adaptive, 3)


def _box_containment_ratio(box_small, box_large):
    """Returns fraction of box_small's area contained within box_large."""
    ix1 = max(float(box_small[0]), float(box_large[0]))
    iy1 = max(float(box_small[1]), float(box_large[1]))
    ix2 = min(float(box_small[2]), float(box_large[2]))
    iy2 = min(float(box_small[3]), float(box_large[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_small = max(1e-6, (float(box_small[2]) - float(box_small[0])) * (float(box_small[3]) - float(box_small[1])))
    return inter / area_small


def smart_nested_nms(boxes, scores, labels, iou_threshold=0.50):
    """
    Applies NMS (IoU >= iou_threshold) to suppress duplicate detections on the same object,
    while explicitly preserving smaller objects nested inside a larger container box.
    """
    if len(boxes) == 0:
        return [], [], []

    boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    keep_indices = nms(boxes_t, scores_t, iou_threshold=iou_threshold).tolist()

    # Safety check: restore any smaller item strictly nested inside a much larger container
    # only if it wasn't suppressed by a similarly-sized duplicate box.
    areas = (boxes_t[:, 2] - boxes_t[:, 0]).clamp(min=0) * (boxes_t[:, 3] - boxes_t[:, 1]).clamp(min=0)
    keep_set = set(keep_indices)
    for idx in torch.argsort(scores_t, descending=True).tolist():
        if idx in keep_set:
            continue
        is_duplicate = False
        is_nested_in_container = False
        for kept in keep_indices:
            kx1 = max(float(boxes_t[idx, 0]), float(boxes_t[kept, 0]))
            ky1 = max(float(boxes_t[idx, 1]), float(boxes_t[kept, 1]))
            kx2 = min(float(boxes_t[idx, 2]), float(boxes_t[kept, 2]))
            ky2 = min(float(boxes_t[idx, 3]), float(boxes_t[kept, 3]))
            inter = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
            union = float(areas[idx] + areas[kept]) - inter
            iou = inter / max(1e-6, union)
            if iou >= iou_threshold:
                if areas[idx] < 0.45 * areas[kept] and _box_containment_ratio(boxes_t[idx], boxes_t[kept]) >= 0.80:
                    is_nested_in_container = True
                else:
                    is_duplicate = True
                    break
        if is_nested_in_container and not is_duplicate:
            keep_indices.append(idx)
            keep_set.add(idx)

    # Sort surviving detections by descending score
    keep_indices.sort(key=lambda i: float(scores_t[i]), reverse=True)
    kept_boxes = [boxes_t[i].tolist() for i in keep_indices]
    kept_scores = [float(scores_t[i]) for i in keep_indices]
    kept_labels = [str(labels[i]) for i in keep_indices]
    return kept_boxes, kept_scores, kept_labels


def run_grounding_dino_stage1(image, processor, model, device, text_prompt=None, base_threshold=0.15):
    """
    Stage 1: High-recall open-vocabulary candidate detection via Grounding DINO.
    Handles transformers API variants (threshold vs box_threshold) and MPS fallback.
    """
    prompt = text_prompt or settings.GROUNDING_DINO_PROMPT
    active_device = device

    inputs = processor(images=image, text=prompt, return_tensors="pt")
    try:
        model_inputs = {k: v.to(active_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**model_inputs)
    except Exception:
        if active_device != "cpu":
            active_device = "cpu"
            model.to("cpu")
            model_inputs = {k: v.to("cpu") if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**model_inputs)
        else:
            raise

    post_fn = processor.post_process_grounded_object_detection
    sig_params = inspect.signature(post_fn).parameters
    post_kwargs = {
        "outputs": outputs,
        "input_ids": model_inputs["input_ids"],
        "text_threshold": base_threshold,
        "target_sizes": [image.size[::-1]],
    }
    if "threshold" in sig_params:
        post_kwargs["threshold"] = base_threshold
    else:
        post_kwargs["box_threshold"] = base_threshold

    result = post_fn(**post_kwargs)[0]
    boxes = result["boxes"].detach().cpu().tolist() if len(result["boxes"]) > 0 else []
    scores = [float(s) for s in result["scores"].detach().cpu().tolist()] if len(result["scores"]) > 0 else []
    raw_labels = result.get("text_labels") if "text_labels" in result else result.get("labels", [])
    labels = [str(lbl).strip() for lbl in raw_labels]

    return boxes, scores, labels, active_device


CANONICAL_STAGE1_TERMS = [
    "glass bottle",
    "plastic bottle",
    "plastic bag",
    "food waste",
    "cardboard",
    "container",
    "wrapper",
    "battery",
    "bottle",
    "crate",
    "paper",
    "jar",
    "can",
    "box",
    "bag",
    "cup",
]


def clean_stage1_label(raw_label):
    """Normalizes concatenated Grounding DINO phrase outputs into a single crisp item label."""
    s = " ".join((raw_label or "").lower().strip().split())
    if not s:
        return "object"

    # If multiple conflicting material-qualified bottle phrases were merged, collapse to 'bottle'
    if "bottle" in s and "glass bottle" in s and "plastic bottle" in s:
        return "bottle"

    # Deduplicate exact repeated words while preserving order (e.g. 'bottle bottle' -> 'bottle')
    words = s.split()
    deduped = " ".join(dict.fromkeys(words))

    matched = [term for term in CANONICAL_STAGE1_TERMS if term in s]
    if not matched:
        return deduped

    # Prefer non-generic structural labels if present (e.g., crate, battery, cardboard)
    for priority in ("crate", "battery", "cardboard", "plastic bag", "food waste"):
        if priority in matched:
            return priority

    # Otherwise pick the single cleanest canonical object noun
    for noun in ("glass bottle", "plastic bottle", "bottle", "jar", "can", "box", "cup", "wrapper", "container", "bag", "paper"):
        if noun in matched:
            return noun
    return matched[0]


def resolve_waste_category(stage1_label, vit_predictions):
    """
    Combines Stage 1 semantic object name with Stage 2 ViT material prediction
    to determine the standardized waste category and recyclability status.
    """
    s1 = (stage1_label or "").lower().strip()
    top_vit = vit_predictions[0] if vit_predictions else {"label": "trash", "score": 0.0}
    vit_label = str(top_vit["label"]).lower().strip()
    vit_score = float(top_vit["score"])

    # Structural container rule: crates are plastic unless strongly predicted as cardboard
    if "crate" in s1:
        if vit_label == "cardboard" and vit_score >= 0.70:
            category = "CARDBOARD"
        else:
            category = "PLASTIC"
    elif "battery" in s1 or vit_label == "battery":
        category = "E-WASTE"
    elif "food" in s1 and vit_label == "biological":
        category = "ORGANIC"
    else:
        category = VIT_TO_STANDARD_CATEGORY.get(vit_label, "TRASH")

    recyclability = settings.STANDARD_RECYCLABILITY_STATUS.get(
        category, "Check local disposal guidelines"
    )
    return category, recyclability, vit_label, vit_score


def classify_crops_stage2(image, boxes, labels, scores, vit_classifier):
    """
    Stage 2: Crops each Stage 1 bounding box with 5% padding and verifies material via ViT.
    """
    img_w, img_h = image.size
    detections = []

    for idx, (box, label, conf) in enumerate(zip(boxes, labels, scores), start=1):
        x1, y1, x2, y2 = [float(c) for c in box]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * 0.05
        pad_y = bh * 0.05

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(img_w, int(round(x2 + pad_x)))
        cy2 = min(img_h, int(round(y2 + pad_y)))

        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            continue

        crop_img = image.crop((cx1, cy1, cx2, cy2))
        vit_preds = vit_classifier(crop_img, top_k=3)
        clean_label = clean_stage1_label(label)
        category, recyclability, vit_label, vit_score = resolve_waste_category(clean_label, vit_preds)

        detections.append(
            {
                "id": idx,
                "box": [x1, y1, x2, y2],
                "item_name": clean_label.title(),
                "stage1_label": clean_label,
                "category": category,
                "recyclability": recyclability,
                "confidence": float(conf),
                "vit_material": vit_label.replace("-", " ").title(),
                "vit_confidence": vit_score,
            }
        )

    return detections


def run_two_stage_pipeline(
    image,
    processor,
    dino_model,
    device,
    vit_classifier,
    auto_adaptive=True,
    manual_threshold=0.25,
):
    """Executes the full Grounding DINO -> Adaptive Threshold / Smart NMS -> ViT Crop pipeline."""
    cand_boxes, cand_scores, cand_labels, active_device = run_grounding_dino_stage1(
        image=image,
        processor=processor,
        model=dino_model,
        device=device,
        base_threshold=0.15,
    )

    adaptive_thresh = compute_adaptive_threshold(cand_scores)
    applied_thresh = adaptive_thresh if auto_adaptive else float(manual_threshold)

    filtered_boxes = []
    filtered_scores = []
    filtered_labels = []
    for box, score, lbl in zip(cand_boxes, cand_scores, cand_labels):
        if score >= applied_thresh:
            filtered_boxes.append(box)
            filtered_scores.append(score)
            filtered_labels.append(lbl)

    nms_boxes, nms_scores, nms_labels = smart_nested_nms(
        filtered_boxes, filtered_scores, filtered_labels, iou_threshold=0.50
    )

    detections = classify_crops_stage2(
        image=image,
        boxes=nms_boxes,
        labels=nms_labels,
        scores=nms_scores,
        vit_classifier=vit_classifier,
    )

    return {
        "detections": detections,
        "adaptive_threshold": adaptive_thresh,
        "applied_threshold": applied_thresh,
        "candidate_count": len(cand_scores),
        "device_used": active_device,
    }


def _rects_overlap(r1, r2):
    """Returns True if two (x1, y1, x2, y2) rectangles overlap."""
    return not (r1[2] <= r2[0] or r1[0] >= r2[2] or r1[3] <= r2[1] or r1[1] >= r2[3])


def draw_annotated_boxes(image, detections):
    """
    Draws color-coded bounding boxes and crisp, non-overlapping labels:
    '#ID | CATEGORY (Item) | Conf%'. Returns an RGB numpy array.
    """
    canvas = np.array(image.convert("RGB")).copy()
    img_h, img_w = canvas.shape[:2]
    thickness = max(2, int(round(min(img_w, img_h) / 260)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.72, min(img_w, img_h) / 900.0))
    text_thickness = max(1, thickness - 1)

    placed_label_rects = []

    # Draw bounding boxes first so label pills sit cleanly on top
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
        color = settings.CATEGORY_COLORS.get(det["category"], (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    # Draw crisp non-overlapping label pills
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
        color = settings.CATEGORY_COLORS.get(det["category"], (200, 200, 200))

        label_text = f"#{det['id']} | {det['category']} ({det['item_name']}) | {det['confidence']:.0%}"
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thickness)
        pad_x, pad_y = 6, 4
        pill_w = tw + 2 * pad_x
        pill_h = th + baseline + 2 * pad_y

        # Candidate anchor positions: just above box, just inside top, shifted down inside box
        lx = max(0, min(img_w - pill_w, x1))
        anchor_ys = [max(0, y1 - pill_h), min(img_h - pill_h, y1 + 2)]
        step = pill_h + 3
        for k in range(1, 8):
            cand_y = min(img_h - pill_h, max(0, y1 + k * step))
            if cand_y not in anchor_ys:
                anchor_ys.append(cand_y)

        chosen_rect = None
        for ly in anchor_ys:
            rect = (lx, ly, lx + pill_w, ly + pill_h)
            if not any(_rects_overlap(rect, prev) for prev in placed_label_rects):
                chosen_rect = rect
                break
        if chosen_rect is None:
            ly = anchor_ys[0]
            chosen_rect = (lx, ly, lx + pill_w, ly + pill_h)

        placed_label_rects.append(chosen_rect)
        rx1, ry1, rx2, ry2 = chosen_rect
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), color, -1)

        # Perceived luminance for readable text contrast
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (15, 15, 15) if lum > 155 else (255, 255, 255)
        cv2.putText(
            canvas,
            label_text,
            (rx1 + pad_x, ry2 - baseline - pad_y),
            font,
            font_scale,
            text_color,
            text_thickness,
            lineType=cv2.LINE_AA,
        )

    return canvas


def display_tracker_options():
    display_tracker = st.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = True if display_tracker == 'Yes' else False
    if is_display_tracker:
        tracker_type = st.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None


def _display_detected_frames(conf, model, st_frame, image, is_display_tracking=None, tracker=None):
    """
    Display the detected objects on a video frame using the YOLOv8 model.

    Args:
    - conf (float): Confidence threshold for object detection.
    - model (YoloV8): A YOLOv8 object detection model.
    - st_frame (Streamlit object): A Streamlit object to display the detected video.
    - image (numpy array): A numpy array representing the video frame.
    - is_display_tracking (bool): A flag indicating whether to display object tracking (default=None).

    Returns:
    None
    """

    # Resize the image to a standard size
    image = cv2.resize(image, (720, int(720*(9/16))))
    device = get_device()

    # Display object tracking, if specified
    if is_display_tracking:
        res = model.track(image, conf=conf, iou=0.45, persist=True, tracker=tracker, device=device)
    else:
        # Predict the objects in the image using the YOLOv8 model
        res = model.predict(image, conf=conf, iou=0.45, device=device)

    # # Plot the detected objects on the video frame
    res_plotted = res[0].plot()
    st_frame.image(res_plotted,
                   caption='Detected Video',
                   channels="BGR",
                   width="stretch"
                   )


def play_youtube_video(conf, model):
    """
    Plays a webcam stream. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_youtube = st.sidebar.text_input("YouTube Video url")

    is_display_tracker, tracker = display_tracker_options()

    if st.sidebar.button('Detect Trash'):
        try:
            video = pafy.new(source_youtube)
            best = video.getbest(preftype="mp4")
            vid_cap = cv2.VideoCapture(best.url)
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading video: " + str(e))


#def play_rtsp_stream(conf, model):
    """
    Plays an rtsp stream. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_rtsp = st.sidebar.text_input("rtsp stream url")
    is_display_tracker, tracker = display_tracker_options()
    if st.sidebar.button('Detect trash'):
        try:
            vid_cap = cv2.VideoCapture(source_rtsp)
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading RTSP stream: " + str(e))


def play_webcam(conf, model):
    """
    Plays a webcam stream. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_webcam = settings.WEBCAM_PATH
    is_display_tracker, tracker = display_tracker_options()
    if st.sidebar.button('Detect Trash'):
        try:
            vid_cap = cv2.VideoCapture(source_webcam)
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker,
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading video: " + str(e))


def play_stored_video(conf, model):
    """
    Plays a stored video file. Tracks and detects objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_vid = st.sidebar.selectbox(
        "Choose a video...", settings.VIDEOS_DICT.keys())

    is_display_tracker, tracker = display_tracker_options()

    with open(settings.VIDEOS_DICT.get(source_vid), 'rb') as video_file:
        video_bytes = video_file.read()
    if video_bytes:
        st.video(video_bytes)

    if st.sidebar.button('Detect Video Trash'):
        try:
            vid_cap = cv2.VideoCapture(
                str(settings.VIDEOS_DICT.get(source_vid)))
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading video: " + str(e))
