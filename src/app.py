# %%
import streamlit as st

# %%
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image



# %%
@st.cache_resource
def load_model():
    model=models.resnet18()
    model.fc=nn.Linear(model.fc.in_features,2)
    model.load_state_dict((torch.load("C:/Users/snave/OneDrive/Desktop/my python/Deep_learing/CNN/Dod-and-cat-classifier/models/resnet18.pth", map_location="cpu")))
    model.eval()
    return model



# %%
model = load_model()

# %%
transform = transforms.Compose([transforms.Resize((224,224)),
                                transforms.ToTensor(),
                                transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
                         ])

# %%
st.title('Dog or Cat Classifier')
st.write('Please upload your Image to be classified')

upload_image=st.file_uploader('Choose your image..',type=['jpeg','jpg','png'])

if upload_image is not None:
    img=Image.open(upload_image).convert('RGB')
    st.image(img,caption='uploaded image',use_column_width=True)

    tensor_img=transform(img).unsqueeze(0)

    with torch.no_grad():
        output=model(tensor_img)
        probs=torch.softmax(output, dim=1)
        predict=torch.argmax(probs, dim=1).item()

        classes = ['Cat','Dog']
        confident=probs[0][predict].item()

        st.subheader(f'Prediction: {classes[predict]}')
        st.write(f'Confidence: {confident:.2f}')




