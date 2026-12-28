import os



# =====================================================================

# EXISTING STREAM & DETECTION CONFIGURATIONS

# =====================================================================

ENABLE_LIVE_STREAM = True

LIVE_STREAM_URL = "rtsp://admin:bhaktapur234@192.168.25.64/Streaming/Channels/101"



ENABLE_DEBUG_IMAGES = False

ENABLE_TRACK_CROPS = False



YOLO_MODEL = "yolov8n.pt"



# =====================================================================

# DATA COLLECTION & LSTM CONFIGURATIONS

# =====================================================================

TRACKING_THRESHOLD_FRAMES = 30  

SEQUENCE_LENGTH = 30  



# BASE_DIR now points cleanly to MediaPipeSkeleton/

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



CUSTOM_DATASET_DIR = os.path.join(BASE_DIR, "custom_dataset")

MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models") 
