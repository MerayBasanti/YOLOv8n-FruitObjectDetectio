import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

# streamlit run app.py

# Set up the page layout and title
st.set_page_config(page_title="Fruit Object Detection", layout="wide")
st.title("Fruit Object Detection using YOLOv8")
st.write("Upload an image containing apples, bananas, or oranges, and the trained YOLOv8 model will detect them!")

# Load the trained model
# Using st.cache_resource ensures the model is only loaded once, improving speed
@st.cache_resource
def load_model():
    # Adjust the path if you move the app.py file
    return YOLO('fruit_detection/yolov8n_training/weights/best.pt')

model = load_model()

# Create a file uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    # Open the uploaded image
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("Detection Results")
        
        with st.spinner('Running inference...'):
            # Convert PIL Image to RGB (if it's not already) and run inference
            image_rgb = image.convert("RGB")
            results = model(image_rgb)
            
            # The plot() method returns a BGR numpy array
            res_plotted = results[0].plot()
            
            # Convert BGR to RGB for correct display in Streamlit
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
            
            # Display the result
            st.image(res_rgb, use_container_width=True)
            
            # Display summary of detections
            st.success("Inference complete!")
            
            # Optional: Print out the raw counts
            boxes = results[0].boxes
            if len(boxes) == 0:
                st.info("No fruits detected.")
            else:
                names = model.names
                detected_classes = [names[int(cls)] for cls in boxes.cls]
                class_counts = {name: detected_classes.count(name) for name in set(detected_classes)}
                
                st.write("**Detected Objects:**")
                for name, count in class_counts.items():
                    st.write(f"- {name.capitalize()}: {count}")
