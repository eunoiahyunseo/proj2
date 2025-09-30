import torch
from diffusers import FluxInpaintPipeline
from diffusers.utils import load_image
from PIL import Image, ImageDraw

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = FluxInpaintPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.load_lora_weights(
    "ali-vilab/In-Context-LoRA", weight_name="film-storyboard.safetensors"
)
pipe = pipe.to(device)


width, height = 1024, 1536
masked_image = Image.open('./flux-dev.png')


# draw = ImageDraw.Draw(masked_image)
# draw.rectangle(
#     [(0, height / 3), (width, height * 2 / 3)], 
#     fill="white"
# )
# masked_image.save("storyboard_step2_masked.png")

# masked_image = Image.open('./storyboard_step2_masked.png')

mask = Image.new("L", (width, height), 0)
draw = ImageDraw.Draw(mask)
draw.rectangle(
    [(0, height / 3), (width, height * 2 / 3)], 
    fill=255
)

print(mask.size)


revised_prompt = "[MOVIE-SHOTS] In a vibrant festival, \
    [SCENE-1] we find <Leo>, a shy boy, standing at the edge of a bustling carnival, eyes wide with awe at the colorful rides and laughter,\
    [SCENE-2] <Leo> fights with friends, playfully pushing each other as they navigate through the crowd,\
    [SCENE-3] culminating in a triumphant moment as he wins a giant stuffed bear, his face beaming with pride as he holds it up for all to see."


print(masked_image)
final_storyboard_image = pipe(
    prompt=revised_prompt,
    image=masked_image,
    mask_image=mask,
    strength=0.9,
    guidance_scale=3.5,
    num_inference_steps=25,
    generator=torch.Generator("cpu").manual_seed(0),
    width=width,
    height=height,
).images[0]

print(final_storyboard_image.size)
final_storyboard_image.save("flux-dev-revised.png")
