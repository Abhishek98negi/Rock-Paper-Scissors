import gradio as gr
import torch
import torchvision
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"

class_names = ["paper", "rock", "scissors"]

# Create EfficientNet_B2 architecture
weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
effnetb2 = torchvision.models.efficientnet_b2(weights=weights)

effnetb2_transforms = weights.transforms()

# Recreate the classifier used during training
effnetb2.classifier = torch.nn.Sequential(
    torch.nn.Dropout(p=0.3, inplace=True),
    torch.nn.Linear(
        in_features=1408,
        out_features=3
    )
)

# Load trained weights
effnetb2.load_state_dict(
    torch.load(
        "models/12_pretrained_effnetb2_feature_extractor_rock_paper_scissors.pth",
        map_location=device,
        weights_only=True
    )
)
effnetb2 = effnetb2.to(device)
effnetb2.eval()

from typing import Tuple, Dict
from timeit import default_timer as timer

def predict(img) -> Tuple[Dict, float]:

    start_time = timer()

    # Ensure RGB image
    img = img.convert("RGB")

    # Transform image
    img = effnetb2_transforms(img).unsqueeze(0).to(device)

    # Inference
    with torch.inference_mode():

        pred_logits = effnetb2(img)

        pred_probs = torch.softmax(pred_logits, dim=1)

    # Create prediction dictionary
    pred_labels_and_probs = {
        class_names[i]: float(pred_probs[0][i])
        for i in range(len(class_names))
    }

    pred_time = round(timer() - start_time, 5)

    return pred_labels_and_probs, pred_time

from pathlib import Path
data_path = Path("data/")
image_path = data_path / "rock_paper_scissors"

test_dir = image_path / "test"



import random
from PIL import Image

# Get a list of all test image filepaths
test_data_paths = list(Path(test_dir).glob("*/*.png"))


# Create a list of example inputs to our Gradio demo
example_list = [[str(filepath)] for filepath in random.sample(test_data_paths, k=3)]
example_list


import gradio as gr

# Create title, description and article strings
title = "Rock Paper Scissors"
description = "An EfficientNetB2 feature extractor computer vision model to classify images of rock, paper or scissors."

# Create the Gradio demo
demo = gr.Interface(fn=predict, # mapping function from input to output
                    inputs=gr.Image(type="pil"), # what are the inputs?
                    outputs=[gr.Label(num_top_classes=3, label="Predictions"), # what are the outputs?
                             gr.Number(label="Prediction time (s)")], # our fn has two outputs, therefore we have two outputs
                    examples=example_list, 
                    title=title,
                    description=description)

# Launch the demo!
demo.launch(debug=False, # print errors locally?
            share=True) # generate a publically shareable URL?

