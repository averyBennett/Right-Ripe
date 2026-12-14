"""Right-Ripe demo app.

  python app/app.py                 # opens a web page: upload / take a photo -> ripeness
  python app/app.py photo.heic ...  # command-line prediction

Accepts JPEG, PNG, WEBP and iPhone HEIC photos of any size; the photo is
EXIF-rotated and resized to 224x224 before the model sees it.
"""
import os, sys
import torch, timm
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
ADVICE = {
    "underripe": "Not ready yet. Good if you plan to eat it later in the week.",
    "ripe": "Ready to eat today or in the next day or two.",
    "overripe": "Past its best for eating fresh. Great for banana bread, smoothies or juice.",
    "spoiled": "Spoiled. Don't buy it.",
}
LOW_CONFIDENCE = 0.6

ck = torch.load(os.path.join(ROOT, "models", "rightripe.pt"), map_location="cpu")
CLASSES = ck["classes"]
model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(ck["state_dict"]); model.eval()


def predict(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB").resize((ck["img"], ck["img"]), Image.BICUBIC)
    x = torch.from_numpy(__import__("numpy").asarray(img).copy()).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        p = torch.softmax(model(((x - MEAN) / STD).unsqueeze(0)), 1)[0]
    return {c: float(p[i]) for i, c in enumerate(CLASSES)}


def explain(probs):
    best = max(probs, key=probs.get)
    msg = f"**{best.upper()}** ({probs[best]:.0%} confident). {ADVICE[best]}"
    if probs[best] < LOW_CONFIDENCE:
        msg += "\n\nLow confidence: try another photo with the fruit filling the frame in good light."
    return msg


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for f in sys.argv[1:]:
            pr = predict(Image.open(f))
            print(f, {k: round(v, 3) for k, v in pr.items()}, "->", max(pr, key=pr.get))
    else:
        import gradio as gr

        def run(img):
            if img is None:
                return {}, ""
            pr = predict(img)
            return pr, explain(pr)

        gr.Interface(fn=run, inputs=gr.Image(type="pil", label="Photo of one banana or orange"),
                     outputs=[gr.Label(num_top_classes=len(CLASSES), label="Ripeness"),
                              gr.Markdown()],
                     title="Right-Ripe", description="Is this banana or orange underripe, ripe or overripe?",
                     flagging_mode="never").launch()
