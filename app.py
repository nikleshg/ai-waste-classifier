import streamlit as st
from PIL import Image
import torch
from torchvision import transforms

# Load your trained model here
model.eval()

st.title("♻️ Waste Classification System")
uploaded_file = st.file_uploader("Upload a waste image...", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    img_tensor = transform(image).unsqueeze(0).to(device)
    outputs = model(img_tensor)
    _, predicted = outputs.max(1)

    st.write(f"Prediction: {train_dataset.classes[predicted.item()]}")