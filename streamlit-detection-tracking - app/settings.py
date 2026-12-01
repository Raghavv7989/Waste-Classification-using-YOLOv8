from pathlib import Path
import sys

# Get the absolute path of the current file
file_path = Path(__file__).resolve()

# Get the parent directory of the current file
root_path = file_path.parent

# Add the root path to the sys.path list if it is not already there
if root_path not in sys.path:
    sys.path.append(str(root_path))

# Root directory of the app
ROOT = root_path

# Sources
IMAGE = 'Image'
#VIDEO = 'Video'
WEBCAM = 'Webcam'
#RTSP = 'RTSP'
#YOUTUBE = 'YouTube'

SOURCES_LIST = [IMAGE, WEBCAM]

# Images config
IMAGES_DIR = ROOT / 'images'
DEFAULT_IMAGE = IMAGES_DIR / 'def.jfif'
DEFAULT_DETECT_IMAGE = IMAGES_DIR / 'def1.jpg'


# Videos config
VIDEO_DIR = ROOT / 'videos'
VIDEO_1_PATH = VIDEO_DIR / 'video_1.mp4'
VIDEO_2_PATH = VIDEO_DIR / 'video_2.mp4'
VIDEO_3_PATH = VIDEO_DIR / 'video_3.mp4'
VIDEO_4_PATH = VIDEO_DIR / 'video_4.mp4'
VIDEO_5_PATH = VIDEO_DIR / 'video_5.mp4'
VIDEOS_DICT = {
    'video_1': VIDEO_1_PATH,
    'video_2': VIDEO_2_PATH,
    'video_3': VIDEO_3_PATH,
    'video_4': VIDEO_4_PATH,
    'video_5': VIDEO_5_PATH,
}


# ML Model config
MODEL_DIR = ROOT / 'weights'
YOLO_WORLD_MODEL = MODEL_DIR / 'yolov8m-worldv2.pt'
DETECTION_MODEL = MODEL_DIR / 'best.pt'
#SEGMENTATION_MODEL = MODEL_DIR / 'yolov8n-seg.pt'

# Open-vocabulary YOLO-World v2 waste classes
YOLO_WORLD_CLASSES = [
    "glass bottle",
    "plastic bottle",
    "plastic crate",
    "metal can",
    "cardboard box",
    "paper",
    "plastic bag",
    "food waste",
    "battery",
    "glass jar",
]

# Map detected labels (both YOLO-World v2 and legacy best.pt) to (High-Level Category, Recyclability Status)
WASTE_CATEGORY_MAP = {
    "glass bottle": ("GLASS", "Recyclable (Rinse & remove caps)"),
    "glass jar": ("GLASS", "Recyclable (Rinse & remove lids)"),
    "plastic bottle": ("PLASTIC", "Recyclable (Empty & rinse)"),
    "plastic crate": ("PLASTIC", "Recyclable / Reusable (Rigid Plastic)"),
    "plastic bag": ("PLASTIC", "Special Drop-off (Soft Plastic / Film)"),
    "metal can": ("METAL", "Recyclable (Empty & rinse)"),
    "cardboard box": ("CARDBOARD", "Recyclable (Flatten dry boxes)"),
    "paper": ("PAPER", "Recyclable (Keep dry & clean)"),
    "food waste": ("ORGANIC", "Compostable / Organic Waste Bin"),
    "battery": ("E-WASTE", "Hazardous / E-Waste Drop-off (Do NOT bin)"),
    # Legacy best.pt labels
    "BIODEGRADABLE": ("ORGANIC", "Compostable / Organic Waste Bin"),
    "CARDBOARD": ("CARDBOARD", "Recyclable (Flatten dry boxes)"),
    "GLASS": ("GLASS", "Recyclable (Rinse & remove caps)"),
    "METAL": ("METAL", "Recyclable (Empty & rinse)"),
    "PAPER": ("PAPER", "Recyclable (Keep dry & clean)"),
    "PLASTIC": ("PLASTIC", "Recyclable (Check resin code)"),
}

# Hugging Face Grounding DINO + Vision Transformer (ViT) config
GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"
GROUNDING_DINO_PROMPT = (
    "bottle. glass bottle. plastic bottle. jar. can. crate. box. cardboard. "
    "paper. bag. plastic bag. cup. wrapper. container. battery. food waste."
)

VIT_MODEL_NAME = "watersplash/waste-classification"

# Standardized category -> Recyclability status
STANDARD_RECYCLABILITY_STATUS = {
    "GLASS": "Recyclable (Rinse & remove caps)",
    "PLASTIC": "Recyclable (Empty & rinse / Check resin)",
    "METAL": "Recyclable (Empty & rinse)",
    "CARDBOARD": "Recyclable (Flatten dry boxes)",
    "PAPER": "Recyclable (Keep dry & clean)",
    "ORGANIC": "Compostable / Organic Waste Bin",
    "E-WASTE": "Hazardous / E-Waste Drop-off (Do NOT bin)",
    "TRASH": "Landfill / Residual Waste",
}

# Color-coded RGB bounding box palette per waste category
CATEGORY_COLORS = {
    "GLASS": (0, 210, 255),       # Cyan
    "PLASTIC": (255, 0, 200),     # Magenta
    "METAL": (255, 140, 0),       # Orange
    "CARDBOARD": (165, 95, 42),   # Brown
    "PAPER": (235, 200, 0),       # Yellow
    "ORGANIC": (40, 195, 75),     # Green
    "E-WASTE": (235, 45, 45),     # Red
    "TRASH": (140, 140, 150),     # Slate Gray
}

VIT_DISPOSAL_GUIDANCE = {
    "battery": (
        "E-WASTE / HAZARDOUS",
        "Special Drop-off Required (Do NOT Bin)",
        "Take batteries to a certified e-waste or hazardous waste drop-off location (many electronics and hardware stores accept them). Tape terminals before transport to prevent short circuits.",
    ),
    "biological": (
        "ORGANIC",
        "Compostable / Organic Bin",
        "Place food scraps and organic waste into your green/compost bin or home compost pile. Avoid mixing with plastics or non-compostable packaging.",
    ),
    "brown-glass": (
        "GLASS",
        "Recyclable (Glass Stream)",
        "Empty and rinse thoroughly, remove metal caps/corks, and place in the glass recycling bin (keep separated by color if required locally).",
    ),
    "green-glass": (
        "GLASS",
        "Recyclable (Glass Stream)",
        "Empty and rinse thoroughly, remove metal caps/corks, and place in the glass recycling bin.",
    ),
    "white-glass": (
        "GLASS",
        "Recyclable (Glass Stream)",
        "Empty and rinse clear glass jars/bottles, remove lids, and place in the glass recycling bin. Do not include broken mirrors, ceramics, or lightbulbs.",
    ),
    "cardboard": (
        "CARDBOARD",
        "Recyclable (Paper & Cardboard)",
        "Flatten all boxes to save space, remove packing tape/plastic inserts, and place in the dry cardboard/paper recycling bin. Greasy pizza boxes belong in compost/trash.",
    ),
    "clothes": (
        "TEXTILES",
        "Donate or Textile Recycling",
        "If clean and wearable, donate to local charities or thrift stores. Damaged textiles should go to dedicated textile recycling drop-off bins—do not place in curbside recycling.",
    ),
    "metal": (
        "METAL",
        "Recyclable (Metal Stream)",
        "Empty and rinse aluminum/tin cans or foil, then place in curbside recycling. Large scrap metal should go to a scrap yard or recycling center.",
    ),
    "paper": (
        "PAPER",
        "Recyclable (Keep Dry & Clean)",
        "Place clean, dry paper, newspapers, and office paper in the paper recycling bin. Shredded paper should be bagged or composted; avoid contaminated/wet paper.",
    ),
    "plastic": (
        "PLASTIC",
        "Recyclable (Rigid Plastic)",
        "Empty, rinse, and replace caps on bottles/containers before placing in the recycling bin. Soft plastic films/bags usually require store drop-off.",
    ),
    "shoes": (
        "FOOTWEAR / TEXTILES",
        "Donate or Specialized Reuse",
        "Usable pairs can be donated; worn-out athletic shoes can often be recycled through brand take-back programs (e.g., Nike Reuse-A-Shoe) or textile drop-off bins.",
    ),
    "trash": (
        "GENERAL WASTE",
        "Landfill / Residual Waste",
        "Non-recyclable mixed or contaminated waste. Dispose of in the general landfill bin after double-checking that no recyclable or hazardous items are mixed in.",
    ),
}

# Webcam
WEBCAM_PATH = 0
