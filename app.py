import os
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms, models
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import cv2
try:
    from torchcam.methods import GradCAM
except ImportError:
    st.error("🚨 **Error**: `torchcam` is not installed. Please install it using: `pip install torchcam`")
    st.stop()
import matplotlib.cm as plt_cm

# Set page config
st.set_page_config(page_title="Chest X-ray Pneumonia Classifier", page_icon="🩺", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .main { background: linear-gradient(to bottom, #e6f0fa, #b3d9ff); }
    .stButton>button { background-color: #0066cc; color: white; border-radius: 8px; padding: 8px 16px; }
    .stSlider { background-color: #f0f4f8; padding: 10px; border-radius: 8px; }
    .stSelectbox { background-color: #f0f4f8; padding: 10px; border-radius: 8px; }
    .stSuccess { background-color: #e6f7e6; border: 1px solid #33cc33; padding: 10px; border-radius: 5px; }
    .stError { background-color: #ffe6e6; border: 1px solid #ff3333; padding: 10px; border-radius: 5px; }
    .stInfo { background-color: #e6f3ff; border: 1px solid #0066cc; padding: 10px; border-radius: 5px; }
    .header { text-align: center; color: #003366; font-size: 2.5em; font-weight: bold; margin-bottom: 20px; }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<div class='header'>🩺 Chest X-ray Pneumonia Classifier</div>", unsafe_allow_html=True)
st.markdown("Classify chest X-ray images as **Normal** or **Pneumonia** using ResNet50 or MobileNetV2 with Grad-CAM visualization.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    base_path = st.text_input("Base Path", value=r"E:\Pneumonia DL Main", help="Directory containing mean_std.pt and model files")
    base_path = os.path.normpath(base_path)
    st.info(f"📂 **Base path**: {base_path}")
    model_choice = st.selectbox("Select Model", ["ResNet50", "MobileNetV2"], help="Choose the model for inference")
    confidence_threshold = st.slider("Confidence Threshold (%)", 0, 100, 80, help="Minimum confidence for predictions")
    show_gradcam = st.checkbox("Show Grad-CAM Visualization", value=True, help="Enable/disable Grad-CAM")
    if st.button("Reset App", key="reset"):
        st.rerun()
    with st.expander("ℹ️ Help"):
        st.markdown("""
            **How to Use**:
            - Upload a JPG/PNG chest X-ray image (max 5MB).
            - Select ResNet50 or MobileNetV2 for inference.
            - Ensure `mean_std.pt` and model files (`Chest_xray_resnet50.pth`, `Chest_xray_resnet50_best.pth`, or `Chest_xray_mobilenetv2.pth`) are in the base path.
            - Adjust the confidence threshold to filter predictions.
            - Enable Grad-CAM to visualize model focus areas.
            - If files are missing, run `train.py` and check the dataset path in its output.
        """)

# Error log
error_log = st.empty()

# Set device
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    error_log.info(f"🔍 **Device**: {device}")
except Exception as e:
    error_log.error(f"🚨 **Error setting device**: {e}")
    st.stop()

# Load mean and std
mean_std_cache = os.path.join(base_path, 'mean_std.pt')
with st.expander("🔍 Debug Info", expanded=True):  # Expanded for visibility
    st.write(f"Checking mean_std.pt at: {mean_std_cache}")
    if os.path.exists(mean_std_cache):
        st.write(f"File exists: {mean_std_cache}")
        try:
            with open(mean_std_cache, 'rb') as f:
                mean, std = torch.load(mean_std_cache, map_location=device)
            error_log.success(f"✅ Loaded mean: {mean}")
            error_log.success(f"✅ Loaded std: {std}")
        except Exception as e:
            error_log.error(f"🚨 **Error loading mean_std.pt**: {e}")
            if st.button("Retry Loading mean_std.pt"):
                st.rerun()
            st.stop()
    else:
        error_log.error(f"🚨 **Error**: `mean_std.pt` not found at {mean_std_cache}. Run the training script or move the file.")
        st.stop()

# Define transform
try:
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    error_log.write("✅ Inference transform defined.")
except Exception as e:
    error_log.error(f"🚨 **Error defining transform**: {e}")
    st.stop()

# Load model
try:
    if model_choice == "ResNet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, 2)
        model_path = os.path.join(base_path, 'Chest_xray_resnet50.pth')
        best_model_path = os.path.join(base_path, 'Chest_xray_resnet50_best.pth')
    else:
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model_path = os.path.join(base_path, 'Chest_xray_mobilenetv2.pth')
        best_model_path = model_path

    with st.expander("🔍 Debug Info", expanded=True):  # Expanded for visibility
        st.write(f"Checking model at: {model_path} or {best_model_path}")
        if os.path.exists(model_path):
            st.write(f"File exists: {model_path}")
            try:
                with open(model_path, 'rb') as f:
                    model.load_state_dict(torch.load(model_path, map_location=device))
                error_log.success(f"✅ {model_choice} model loaded from {model_path}.")
            except Exception as e:
                error_log.error(f"🚨 **Error loading model from {model_path}**: {e}")
                if st.button("Retry Loading Model"):
                    st.rerun()
                st.stop()
        elif os.path.exists(best_model_path) and model_choice == "ResNet50":
            st.write(f"File exists: {best_model_path}")
            try:
                with open(best_model_path, 'rb') as f:
                    model.load_state_dict(torch.load(best_model_path, map_location=device))
                error_log.success(f"✅ {model_choice} model loaded from {best_model_path}.")
            except Exception as e:
                error_log.error(f"🚨 **Error loading model from {best_model_path}**: {e}")
                if st.button("Retry Loading Model"):
                    st.rerun()
                st.stop()
        else:
            error_log.error(f"🚨 **Error**: Model file not found at {model_path} or {best_model_path}. Run the training script.")
            st.stop()

    model = model.to(device)
    model.eval()
    error_log.write(f"✅ {model_choice} model ready for inference.")
except Exception as e:
    error_log.error(f"🚨 **Error initializing model**: {e}")
    st.stop()

# File uploader
st.subheader("📤 Upload Image")
uploaded_file = st.file_uploader("Choose a chest X-ray image (JPG/PNG, max 5MB)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Validate image
    try:
        if uploaded_file.size > 5 * 1024 * 1024:
            error_log.error("🚨 **Error**: Image size exceeds 5MB. Please upload a smaller image.")
            st.stop()
        img = Image.open(uploaded_file).convert('RGB')
        error_log.write("✅ Image loaded successfully.")
    except Exception as e:
        error_log.error(f"🚨 **Error loading image**: {e}. Please upload a valid JPG/PNG image.")
        st.stop()

    # Display image
    st.subheader("🖼️ Uploaded Image")
    st.image(img, caption="Input X-ray Image", use_container_width=True)

    # Process image
    st.subheader("🔍 Analysis")
    progress_bar = st.progress(0)
    try:
        with st.spinner("Processing image..."):
            input_tensor = transform(img).unsqueeze(0).to(device)
            progress_bar.progress(50)

            # Run inference
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output, dim=1)[0]
                pred_class_idx = torch.argmax(probabilities).item()
                pred_class = ['NORMAL', 'PNEUMONIA'][pred_class_idx]
                pred_prob = probabilities[pred_class_idx].item() * 100
            progress_bar.progress(100)
    except Exception as e:
        error_log.error(f"🚨 **Error during inference**: {e}")
        st.stop()

    # Display prediction
    st.subheader("📊 Prediction")
    if pred_prob >= confidence_threshold:
        color = "green" if pred_class == "NORMAL" else "red"
        st.markdown(f"<h3 style='color:{color};'>Prediction: {pred_class} ({model_choice})</h3>", unsafe_allow_html=True)
        st.markdown(f"**Confidence**: {pred_prob:.2f}%")

        # Confidence bar chart
        try:
            fig, ax = plt.subplots(figsize=(6, 2))
            ax.barh(['Confidence'], [pred_prob], color=color, height=0.4)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Confidence (%)')
            ax.set_title('Prediction Confidence')
            st.pyplot(fig)
            st.balloons()  # Balloons effect
        except Exception as e:
            error_log.warning(f"⚠️ **Error displaying confidence chart**: {e}")
    else:
        error_log.warning(f"⚠️ Confidence ({pred_prob:.2f}%) is below threshold ({confidence_threshold}%). Try another image.")

    # Grad-CAM
    if show_gradcam:
        st.subheader("🧠 Grad-CAM Visualization")
        st.write(f"Regions the {model_choice} model focused on for the prediction.")
        try:
            progress_bar = st.progress(0)
            with st.spinner("Generating Grad-CAM..."):
                target_layer = "layer4" if model_choice == "ResNet50" else "features"
                cam_extractor = GradCAM(model, target_layer=target_layer)
                output = model(input_tensor)
                activation_map = cam_extractor(pred_class_idx, output)
                cam = activation_map[0].squeeze(0).cpu().detach().numpy()
                cam = np.maximum(cam, 0)
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                original_size = img.size
                cam_resized = cv2.resize(cam, original_size, interpolation=cv2.INTER_CUBIC)
                cam_smooth = cv2.GaussianBlur(cam_resized, (21, 21), 0)
                heatmap = plt_cm.jet(cam_smooth)[:, :, :3]
                heatmap = (heatmap * 255).astype(np.uint8)
                img_array = np.array(img).astype(np.float32)
                alpha, beta = 0.4, 0.6
                result_array = (alpha * heatmap + beta * img_array).astype(np.uint8)
                result = Image.fromarray(result_array)
                progress_bar.progress(100)

            cols = st.columns(2)
            with cols[0]:
                st.image(img, caption="Original Image", use_container_width=True)
            with cols[1]:
                st.image(result, caption=f"Grad-CAM ({pred_class})", use_container_width=True)
        except Exception as e:
            error_log.warning(f"⚠️ **Grad-CAM failed**: {e}. Prediction is still valid.")