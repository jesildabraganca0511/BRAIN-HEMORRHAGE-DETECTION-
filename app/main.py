import os
import io
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
import uvicorn

from preprocessing import preprocess_image
from prediction import HemorrhagePrediction

# Get base directories
APP_DIR = os.path.dirname(__file__)  # D:/brain_hemorrhage_app/app
BASE_DIR = os.path.dirname(APP_DIR)  # D:/brain_hemorrhage_app

# Initialize FastAPI app
app = FastAPI(title="Brain Hemorrhage Detection API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set up static and templates
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(APP_DIR, "templates"))

# Define model path
MODEL_PATH = os.path.join(BASE_DIR, "models", "brain_hemorrhage_model_04_05_before (1).h5")

# Initialize predictor
predictor = HemorrhagePrediction(MODEL_PATH)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main HTML page."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload/")
async def upload_file(file: UploadFile = File(...), windowing_type: str = Form("Sigmoid")):
    """
    Handle file upload and return prediction results.
    
    Args:
        file: Uploaded DICOM file
        windowing_type: Type of windowing to apply
        
    Returns:
        JSON response with prediction results and image data
    """
    try:
        # Check if file is provided
        if not file:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Check file extension
        if not file.filename.lower().endswith(('.dcm', '.dicom')):
            raise HTTPException(
                status_code=400, 
                detail="Invalid file format. Only DICOM (.dcm) files are accepted."
            )
        
        # Read file content
        file_content = await file.read()
        
        # Preprocess image
        processed_data = preprocess_image(
            file_content,
            width=224,
            height=224,
            type_of_windowing=windowing_type
        )
        
        # Get prediction
        prediction_result = predictor.predict(processed_data["model_input"])
        
        # Convert binary image data to base64 for display in HTML
        original_base64 = base64.b64encode(processed_data["original_image"]).decode("utf-8")
        processed_base64 = base64.b64encode(processed_data["processed_image"]).decode("utf-8")
        
        # Return results
        return JSONResponse({
            "filename": file.filename,
            "prediction": prediction_result,
            "original_image": f"data:image/png;base64,{original_base64}",
            "processed_image": f"data:image/png;base64,{processed_base64}"
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """Load model at startup."""
    try:
        print(f"Loading model from {MODEL_PATH}")
        predictor.load()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise HTTPException(status_code=500, detail="Error loading the model")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
