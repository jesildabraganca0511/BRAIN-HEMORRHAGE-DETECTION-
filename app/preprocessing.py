import os
import numpy as np
import cv2
import pydicom
from io import BytesIO
from PIL import Image
import tempfile

def get_parameter_values(img):
    """Extract window parameters from DICOM image."""
    parameters = {
        "window_width": img.WindowWidth,
        "window_center": img.WindowCenter,
        "intercept": img.RescaleIntercept,
        "slope": img.RescaleSlope
    }
    return {i: get_first_value(j) for i, j in parameters.items()}

def get_first_value(v):
    """Get the first value from a MultiValue DICOM attribute."""
    if isinstance(v, pydicom.multival.MultiValue):
        return int(v[0])
    else:
        return int(v)

def windowing(imgs, window_center, window_width, intercept=0, slope=1):
    """Apply windowing to the DICOM image."""
    img = imgs.pixel_array
    img = img * slope + intercept
    min_val = window_center - window_width // 2
    max_val = window_center + window_width // 2
    img[img < min_val] = min_val
    img[img > max_val] = max_val
    return img

def sigmoid_windowing(dicom_image, width, center, U=1.0, eps=(1.0 / 255.0)):
    """Apply sigmoid windowing to the DICOM image."""
    img = dicom_image.pixel_array
    param_values = get_parameter_values(dicom_image)
    slope = param_values['slope']
    intercept = param_values['intercept']
    img = img * slope + intercept
    ue = np.log((U / eps) - 1.0)
    W = (2 / width) * ue
    b = ((-2 * center) / width) * ue
    z = W * img + b
    img = U / (1 + np.exp(-z))
    img = (img - np.min(img)) / (np.max(img) - np.min(img))
    return img

def sigmoid_window_bsb(dcm, window_center, window_width):
    """Apply BSB sigmoid windowing to the DICOM image."""
    img = dcm.pixel_array * dcm.RescaleSlope + dcm.RescaleIntercept
    z = (img - window_center) / window_width
    z = np.clip(z, -15, 15)
    U = 255
    img = U / (1 + np.exp(-z))
    return img.astype(np.uint8)

def sigmoid_bsb_window(dcm):
    """Create BSB (Brain, Subdural, Bone) image from DICOM."""
    brain_img = sigmoid_window_bsb(dcm, 40, 80)
    subdural_img = sigmoid_window_bsb(dcm, 80, 200)
    bone_img = sigmoid_window_bsb(dcm, 600, 2000)

    bsb_img = np.zeros((brain_img.shape[0], brain_img.shape[1], 3))
    bsb_img[:, :, 0] = brain_img
    bsb_img[:, :, 1] = subdural_img
    bsb_img[:, :, 2] = bone_img
    return bsb_img

def normalize_data(img):
    """Normalize image to [0, 1] range."""
    min_val = np.min(img)
    max_val = np.max(img)
    img = (img - min_val) / (max_val - min_val)
    return img

def resize_data(image, width, height):
    """Resize image to specified dimensions."""
    return cv2.resize(image, (width, height))

def save_temporary_file(file_content):
    """Save uploaded file content to a temporary file."""
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.dcm')
    temp_file.write(file_content)
    temp_file.close()
    return temp_file.name

def preprocess_image(file_content, width=224, height=224, type_of_windowing='Sigmoid'):
    """
    Preprocess the uploaded DICOM image.
    
    Args:
        file_content: Binary content of the uploaded file
        width: Target image width
        height: Target image height
        type_of_windowing: Type of windowing to apply ('Sigmoid', 'Window', or 'Sigmoid_BSB')
        
    Returns:
        Preprocessed image as numpy array ready for model input
    """
    # Save uploaded file to temp location
    temp_file_path = save_temporary_file(file_content)
    
    try:
        # Read DICOM file
        dcm_image = pydicom.dcmread(temp_file_path)
        
        # Apply specified windowing
        if type_of_windowing == 'Sigmoid':
            params = get_parameter_values(dcm_image)
            img = sigmoid_windowing(dcm_image, params['window_width'], params['window_center'])
            img = np.repeat(img[:, :, np.newaxis], 3, axis=2)
        elif type_of_windowing == 'Window':
            params = get_parameter_values(dcm_image)
            img = windowing(dcm_image, params['window_width'], params['window_center'])
            img = np.repeat(img[:, :, np.newaxis], 3, axis=2)
        elif type_of_windowing == "Sigmoid_BSB":
            img = sigmoid_bsb_window(dcm_image)
        
        # Normalize and resize
        normalized_img = normalize_data(img)
        resized_img = resize_data(normalized_img, width, height)
        
        # Convert to format expected by the model
        model_input = resized_img.astype(np.float32)
        
        # Make a copy of the original image for display
        original_img = dcm_image.pixel_array
        original_img = normalize_data(original_img)
        original_img = resize_data(original_img, width, height)
        
        # Convert to PIL Image for saving/displaying
        pil_original = Image.fromarray((original_img * 255).astype(np.uint8))
        pil_processed = Image.fromarray((resized_img[:,:,0] * 255).astype(np.uint8))
        
        # Save images to byte arrays
        original_bytes = BytesIO()
        processed_bytes = BytesIO()
        
        pil_original.save(original_bytes, format='PNG')
        pil_processed.save(processed_bytes, format='PNG')
        
        original_bytes.seek(0)
        processed_bytes.seek(0)
        
        return {
            "model_input": model_input,
            "original_image": original_bytes.getvalue(),
            "processed_image": processed_bytes.getvalue()
        }
    
    finally:
        # Clean up the temporary file
        os.unlink(temp_file_path)