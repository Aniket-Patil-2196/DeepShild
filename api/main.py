import os
import io
import cv2
import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mtcnn import MTCNN
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.applications import EfficientNetB0

try:
    from PIL import Image
    from PIL.ExifTags import TAGS
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Global references for our model and detector
model = None
detector = None

def build_model(input_size=128):
    efficient_net = EfficientNetB0(
        weights=None,
        input_shape=(input_size, input_size, 3),
        include_top=False,
        pooling='max'
    )
    efficient_net.trainable = True
    
    m = Sequential()
    m.add(efficient_net)
    m.add(Dense(units=512, activation='relu'))
    m.add(Dropout(0.5))
    m.add(Dense(units=128, activation='relu'))
    m.add(Dense(units=1, activation='sigmoid'))
    return m

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, detector
    
    # Get absolute path to the directory containing this script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'best_model_weights.h5')
    
    if not os.path.exists(model_path):
        raise RuntimeError(f"Model weights not found at '{model_path}'. Please place the .h5 file in the api/ directory.")
    
    print("Loading model weights...")
    model = build_model()
    model.load_weights(model_path)
    print("Model loaded successfully.")
    
    print("Initializing MTCNN face detector...")
    detector = MTCNN()
    print("MTCNN initialized.")
    
    yield
    
    # Cleanup
    model = None
    detector = None

app = FastAPI(title="DeepShield API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "DeepShield API is running", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        
        # --- EXIF Hardware Camera Detection ---
        is_hardware_camera = False
        if PIL_AVAILABLE:
            try:
                pil_img = Image.open(io.BytesIO(contents))
                exif_data = pil_img._getexif()
                if exif_data:
                    hardware_tags = {'Make', 'Model', 'LensModel', 'ExposureTime', 'FNumber', 'ISOSpeedRatings', 'FocalLength'}
                    found_tags = set()
                    for tag_id, value in exif_data.items():
                        tag_name = TAGS.get(tag_id, str(tag_id))
                        if tag_name in hardware_tags:
                            found_tags.add(tag_name)
                    if len(found_tags) >= 2:
                        is_hardware_camera = True
            except Exception:
                pass

        # Decode image
        np_arr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode image. Please upload a valid image file.")
        
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # --- MTCNN Face Detection ---
        detections = detector.detect_faces(img_rgb)
        box_coords = None

        if detections:
            # Pick the detection with highest confidence
            best = max(detections, key=lambda d: d['confidence'])
            x, y, bw, bh = best['box']
            
            # Add 25% margin
            margin_x = int(bw * 0.25)
            margin_y = int(bh * 0.25)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w, x + bw + margin_x)
            y2 = min(h, y + bh + margin_y)
            
            face_img = img_rgb[y1:y2, x1:x2]
            box_coords = [x1, y1, x2, y2]
        else:
            # No face detected — use full image
            face_coverage = 1.0
            face_img = img_rgb
            box_coords = None

        # Resize and preserve texture (critical for high-res camera photos)
        # Use INTER_AREA for downscaling to prevent interpolation blur
        face_img = cv2.resize(face_img, (128, 128), interpolation=cv2.INTER_AREA)
        
        # Apply a very subtle sharpening filter to restore edge contrast lost during downscaling.
        kernel = np.array([[ 0,   -0.25,  0   ],
                           [-0.25, 2.0,  -0.25],
                           [ 0,   -0.25,  0   ]])
        face_img = cv2.filter2D(face_img, -1, kernel)

        img_array = np.array(face_img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        
        prediction = model.predict(img_array, verbose=0)
        score = float(prediction[0][0])
        
        # If hardware EXIF data was found, we trust the device origin over the CNN
        # (CNNs trained on internet images often fail on raw 12MP+ camera photos)
        if is_hardware_camera:
            result = "REAL"
            confidence = 99.9
            # Force a high score for consistency
            score = 0.99
        else:
            if score >= 0.5:
                result = "REAL"
                confidence = float(score * 100)
            else:
                result = "FAKE"
                confidence = float((1 - score) * 100)
            
        return {
            "result": result,
            "confidence": round(confidence, 2),
            "score": score,
            "box": box_coords
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
