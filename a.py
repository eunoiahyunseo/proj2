import torch
from diffusers import FluxPipeline
from diffusers.utils import load_image
device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload() #save some VRAM by offloading the model to CPU. Remove this if you have enough GPU power

pipe.load_lora_weights(
    "ali-vilab/In-Context-LoRA", weight_name="film-storyboard.safetensors"
)
pipe = pipe.to(device)

prompt = "[MOVIE-SHOTS] In a vibrant festival, \
    [SCENE-1] we find <Leo>, a shy boy, standing at the edge of a bustling carnival, eyes wide with awe at the colorful rides and laughter,\
    [SCENE-2] transitioning to him reluctantly trying a daring game, his friends cheering him on, \
    [SCENE-3] culminating in a triumphant moment as he wins a giant stuffed bear, his face beaming with pride as he holds it up for all to see."

prompt_custom = "[MOVIE-SHOTS] In a remote lighthouse battered by a storm, \
[SCENE-1] we see <Arthur>, an old lighthouse keeper, calmly gazing at the raging waves outside while repairing his old radio equipment,\
[SCENE-2] transitioning to him hearing a faint distress call crackle through the radio, and he desperately turns the dials, trying to pinpoint the coordinates amidst the storm, \
[SCENE-3] culminating in the moment he successfully identifies the clear coordinates and relays them to the coast guard, letting out a weary breath as he watches the faint light of a rescue boat head into the darkness."


prompt_custom2 = "[MOVIE-SHOTS] In a stormy lighthouse,\
[SCENE-1] we find <Arthur>, an old keeper, fixing his radio,\
[SCENE-2] a faint distress call comes in, and he frantically works the dials to find the signal's location,\
[SCENE-3] culminating in him sending the correct coordinates, then watching with relief as a rescue boat's light cuts through the storm"


prompt_two_prompt = "[MOVIE-SHOTS] In a coding competition, \
    [SCENE-1] we find <Hyunseo>, a handsome boy, sitting at his desk, focused intently on his laptop screen,\
    [SCENE-2] <Hyunseo> won the competition, celebrating with his friends while lifting his laptop."


image = pipe(
    prompt,
    height=1536,
    width=1024,
    guidance_scale=3.5,
    num_inference_steps=20,
    max_sequence_length=512,
    generator=torch.Generator("cpu").manual_seed(0)
).images[0]
image.save("flux-dev.png")
