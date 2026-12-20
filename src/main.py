from pathlib import Path
import torch 
from torchvision.transforms.functional import to_tensor , to_pil_image 
from AutoEncoder import AutoEncoder
from PIL import Image 

BATCH_SIZE = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_FILE  = Path(__file__).resolve().parent  / "auto_encoder.pth"
TEST_FOLDER_IMAGES = Path(__file__).resolve().parent.parent / "data" / "test_data"
GENERATED_IMAGES_FOLDER = Path(__file__).resolve().parent.parent / "data" / "generated_images"
state = torch.load(MODEL_FILE , map_location=DEVICE , weights_only = True)
model = AutoEncoder().to(DEVICE)
model.load_state_dict(state)
model.eval()

img_file = TEST_FOLDER_IMAGES / "apple.png"
img = Image.open(img_file)
assert img.mode == "RGB" , "image must be in RGB format"
img = img.resize((32,32), Image.Resampling.LANCZOS)
img = to_tensor(img).unsqueeze(0).to(DEVICE)

with torch.inference_mode() : 
    
    encoded = model.encoder(img)
    decoded = model.decoder(encoded)
    decoded_img = to_pil_image(decoded.squeeze(0).cpu())
    new_img_file_decoded = GENERATED_IMAGES_FOLDER / f"{img_file.stem}_32x32_decoded.png"
    decoded_img.save(new_img_file_decoded)
    original_img_resized = to_pil_image(img.squeeze(0).cpu())
    new_img_file_original = GENERATED_IMAGES_FOLDER / f"{img_file.stem}_32x32_original.png"
    original_img_resized.save(new_img_file_original)
    for i in range(10) : 
        x = torch.rand(64,4,4).unsqueeze(0).to(DEVICE)
        y = to_pil_image(model.decoder(x).squeeze(0).cpu())
        new_img_genrated = GENERATED_IMAGES_FOLDER / f"generated_{i}.png"
        y.save(new_img_genrated)


