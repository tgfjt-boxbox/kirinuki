"""Generate webcam-style training frames with an Apache-2.0 text-to-image model (#331).

Run through agent/train-mps: `--gen SET START COUNT [BATCH [CHUNK]]` writes .cache/train-out/gen/SET/<prefix><index>.jpg (640x480, or 480x640 for PORTRAIT sets)
and appends one JSON line per image (index, seed, prompt) to .cache/train-out/gen/SET/manifest.jsonl. SET names a row of SETS.
Image <index> depends only on SET and <index>, so a stopped run continues by skipping the files that exist.
The person, clothes and noise seed come from <index> alone, so the same index in two sets shows the same person.
With CHUNK, the text encoder and the transformer (7.5 GB each) are never in memory together: the prompts of CHUNK images
are encoded, the encoder is dropped, and the transformer generates them. This halves the peak for a machine short on memory.
The model (FLUX.2 klein 4B, Apache-2.0) and its Python packages are read from GEN_ROOT, both outside git.
"""
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

ORG = Path(__file__).resolve().parents[2]
GEN_ROOT = ORG / ".cache/kirinuki/x40"

PEOPLE = ["young woman", "young man", "middle-aged woman", "middle-aged man", "elderly woman", "elderly man",
          "teenage girl", "teenage boy", "woman in her thirties", "man in his thirties",
          "woman with long hair", "man with a beard", "woman with curly hair", "bald man", "woman with short hair",
          "man with long hair", "woman wearing a hijab", "man wearing glasses", "woman wearing glasses"]
ORIGINS = ["East Asian", "South Asian", "Black", "white", "Hispanic", "Middle Eastern", "Southeast Asian", "Japanese"]
CLOTHES = ["a white long-sleeved shirt", "a dark hoodie", "a short-sleeved t-shirt", "a knitted sweater", "a suit jacket",
           "a plaid shirt", "a sleeveless top", "a loose cardigan", "a striped shirt", "a denim jacket", "a black turtleneck",
           "a bright red sweatshirt", "a beige blouse", "a grey t-shirt"]
EXTRAS = ["", "", "", "", "wearing over-ear headphones", "wearing a headset with a microphone", "wearing a baseball cap",
          "wearing earbuds", "with hair tied back", "wearing a beanie"]
ROOMS = ["a home office with a bookshelf", "a bedroom", "a living room with a sofa", "a kitchen", "an open-plan office",
         "a room with a plain white wall", "a room with a window behind, backlit", "a dim room lit by the monitor", "a cluttered desk room",
         "a meeting room with a whiteboard", "a room with plants and posters", "a wooden-walled room", "a dorm room",
         "a room with curtains and a lamp", "a garage workshop", "a cafe"]
LOOKS = ["laptop webcam footage, slightly noisy", "a frame from a video call", "webcam photo, soft indoor light",
         "low-resolution webcam frame, flat lighting", "a frame from a livestream, sharp", "phone front camera video frame"]
# (weight, framing, actions)
WEBCAM = [
    (30, "upper body, facing the camera", [
        "showing a peace sign with one hand next to the face", "holding up an open palm toward the camera",
        "pointing one index finger up", "giving a thumbs up", "making an OK sign with one hand", "waving one hand",
        "showing the rock gesture with one hand", "holding up two fingers", "holding up three fingers", "showing a fist",
        "showing both open palms next to the shoulders", "making peace signs with both hands", "raising both arms above the head",
        "holding up four fingers", "pointing at the camera", "making a stop gesture with one hand"]),
    (25, "close to the camera, forearms entering the frame from the bottom edge", [
        "reaching one open hand toward the lens, the hand large in the frame", "holding both hands up close to the camera",
        "spreading the fingers of one hand right in front of the camera", "gesturing with both hands while talking, hands large in the frame",
        "counting on the fingers close to the camera", "one forearm with a sleeve crossing the lower corner of the frame, hand raised",
        "both forearms coming up from the bottom corners of the frame, palms open",
        "moving one hand quickly in front of the chest, the hand motion-blurred", "clapping the hands in front of the chest",
        "adjusting the camera with one arm stretched to the edge of the frame"]),
    (20, "head and shoulders, facing the camera", [
        "listening quietly", "talking", "smiling", "looking slightly to the side", "resting the chin on one hand",
        "touching the hair with one hand", "leaning toward the camera", "laughing", "tilting the head", "one hand covering the mouth"]),
    (15, "upper body, facing the camera", [
        "holding a coffee mug", "holding a smartphone next to the face", "holding up a book", "holding a water bottle",
        "holding a pen and a notebook", "showing a small box to the camera", "holding a sheet of paper up", "drinking from a glass",
        "holding a game controller", "holding a banana", "holding a stuffed toy", "holding a tablet"]),
    (10, "standing two meters from the camera, body visible down to the knees", [
        "showing a peace sign with one raised hand", "holding up an open palm", "giving a thumbs up", "pointing one finger up",
        "making an OK sign", "waving", "arms crossed", "hands on the hips"]),
]


GESTURES = [
    "showing a peace sign", "showing an open palm", "pointing one index finger up", "holding up two fingers pressed together",
    "holding up three fingers", "holding up four fingers", "making an OK sign", "showing the rock gesture", "giving a thumbs up",
    "giving a thumbs down", "holding up a fist", "making a phone-call gesture with thumb and little finger",
    "making a stop gesture with the palm forward", "holding one finger to the lips", "showing a peace sign with the back of the hand"]
SIDES = ["with the right hand raised beside the head", "with the left hand raised beside the head",
         "with one hand raised at shoulder height", "with one hand held in front of the chest", "with both hands raised"]
DISTANT = [
    (55, "standing about two meters from the camera, small in the frame, body visible down to the thighs",
     [f"{g} {s}" for g in GESTURES for s in SIDES]),
    (45, "sitting on a chair about one and a half meters from the camera, the upper body small in the frame",
     [f"{g} {s}" for g in GESTURES for s in SIDES]),
]
HOME_LOOKS = ["phone front camera selfie, handheld, slightly tilted", "a frame from a video call on a phone",
              "laptop webcam footage, slightly noisy", "low-resolution webcam frame, flat lighting", "selfie video frame, dim indoor light"]
HOME_ROOMS = ["a living room, on a sofa with large patterned cushions right behind", "bed, against white pillows and a floral blanket",
              "the driver's seat of a car, the headrest and side window right behind", "front of floral wallpaper, close to the wall",
              "bed, leaning on a quilted leather headboard", "an armchair with a knitted blanket over its back",
              "front of a wardrobe with hanging clothes", "a truck cabin with seats and a curtain behind",
              "a child's room with toys and stuffed animals right behind", "front of heavy patterned curtains",
              "a hallway with coats on hooks right behind", "a kitchen, close to a tiled wall with shelves",
              "front of a carpet hanging on the wall", "a bedroom with a pile of laundry on the bed behind",
              "the back seat of a car", "a room with a bunk bed and bedding right behind", "front of a wall crowded with framed pictures",
              "a sofa bed with a fur throw and pillows", "a balcony with laundry hanging behind", "a room with a large plush toy on the sofa behind"]
HOME = [
    (70, "head and shoulders, close to the camera, the background close behind", [
        "with a neutral face", "smiling", "with the mouth open in surprise", "frowning", "with the eyes closed", "looking at the camera",
        "looking away", "talking", "yawning", "raising the eyebrows"]),
    (30, "upper body, close to the camera, the background close behind", [
        "with a neutral face", "smiling", "resting the head on one hand", "holding the phone at arm's length", "waving one hand",
        "showing a peace sign", "arms crossed", "scratching the head"]),
]
FAR = [
    (50, "seen in a wide-angle shot of a large hall, the whole body tiny in the frame, far from the camera, lots of empty floor and ceiling around",
     [f"{g} {s}" for g in GESTURES for s in SIDES]),
    (30, "seen from far away across a big open-plan office, the whole body tiny in the frame, about six meters from the camera",
     [f"{g} {s}" for g in GESTURES for s in SIDES]),
    (20, "one of three people standing far away at the back of a wide room, all tiny in the frame",
     [f"{g} {s}" for g in GESTURES for s in SIDES]),
]
PALMS = [
    (60, "very close to the camera, both hands large at the left and right edges of the frame, cut off by the frame edges", [
        "raising both open palms beside the face, wrists and forearms reaching the bottom edge",
        "holding both spread hands up at the sides of the face, the forearms entering from the bottom corners",
        "showing both palms to the lens, one hand touching the side edge of the frame",
        "raising both hands with the fingers spread, the hands as large as the face",
        "waving both hands next to the head, the forearms bare"]),
    (40, "close to the camera, one hand large at the edge of the frame, cut off by the frame edge", [
        "raising one open palm beside the face, the forearm reaching the bottom corner",
        "holding one spread hand near the side edge of the frame, the wrist cut off by the bottom edge",
        "showing a peace sign with a large hand at the frame edge", "pointing up with a large hand at the frame edge"]),
]
BIG = [
    (35, "very close to the camera, one hand very large in the frame", [
        "pointing at the lens with the index finger", "showing a fist to the lens", "giving a thumbs up right in front of the lens",
        "making an OK sign in front of the lens", "showing the back of the hand", "reaching toward the lens with the fingers curled",
        "holding up two fingers in front of the face", "covering half of the face with one open hand", "pinching the fingers in front of the lens"]),
    (35, "close to the camera, both hands large in the frame", [
        "making a heart shape with both hands", "both fists raised beside the face", "interlocking the fingers in front of the chin",
        "both hands framing the face", "crossing both forearms in front of the chest", "both hands reaching toward the camera",
        "counting on the fingers of both hands", "pressing both palms together in front of the chest"]),
    (30, "close to the camera, a large hand entering from the bottom or side edge of the frame, cut off by the edge", [
        "raising a hand from the bottom edge with the fingers spread", "a hand swiping across the frame, slightly motion-blurred",
        "a forearm crossing the frame diagonally from the corner", "waving a large hand at the side edge of the frame",
        "showing a peace sign from the bottom corner"]),
]
PALM_CLOTHES = ["a short-sleeved t-shirt", "a sleeveless top", "a grey sweatshirt with the sleeves pushed up", "a tank top",
                "a white crew-neck sweatshirt with rolled-up sleeves", "a polo shirt", "a short-sleeved shirt"]
BLEND_ROOMS = ["front of a plain white wall, the clothes also white", "front of a black wall, the clothes also black",
               "a dim room, the clothes black and fading into the shadows", "front of a beige wall, the clothes also beige",
               "front of a grey wall, the clothes also grey", "front of a dark brown wood bookshelf, the clothes also dark brown",
               "a room backlit by a bright window that washes out the edges of the hair and shoulders", "front of a navy curtain, the clothes also navy",
               "front of a cream sofa, the clothes also cream", "a dark car interior at night, the clothes also black",
               "front of a dark green wall, the clothes also dark green", "front of a light blue wall, the clothes also light blue"]
BLEND_CLOTHES = ["plain clothes", "a plain long-sleeved top", "a plain sweater", "a plain t-shirt"]
SELFIE_LOOKS = ["an ordinary phone front camera selfie, unedited", "a plain phone selfie, slightly soft focus, indoor light",
                "a front camera selfie taken at arm's length, slightly from below", "a phone selfie, uneven light, visible noise"]
SELFIE_ROOMS = ["front of old patterned wallpaper", "front of a patterned carpet hanging on the wall", "an old apartment, sitting on a sofa, its back right behind the shoulders",
                "a high-backed armchair, its back visible on both sides of the head", "a gaming chair, its back visible behind the shoulders", "front of a plain painted wall",
                "bed, leaning on pillows", "the driver's seat of a car", "a small kitchen with wooden cupboards", "front of long curtains",
                "a living room, a couch with a throw blanket right behind", "a room with a bookshelf and a door"]
SELFIE = [(100, "head and shoulders, facing the camera, the face in the center, the shoulders filling the bottom of the frame, no hands visible", [
    "with a neutral face", "with a neutral face", "with a slight smile", "with the mouth wide open", "with the eyes closed", "with a tired look"])]
SELFIE_CLOTHES = CLOTHES + ["a printed t-shirt", "a floral dress", "a black t-shirt", "a tracksuit jacket"]
PORTRAIT = {"selfie"}  # 480x640 instead of 640x480
# set name -> (file prefix, scenes, rooms, looks[, clothes])
SETS = {"webcam": ("g", WEBCAM, ROOMS, LOOKS), "distant": ("d", DISTANT, ROOMS, LOOKS), "home": ("e", HOME, HOME_ROOMS, HOME_LOOKS),
        "palms": ("p", PALMS, ROOMS, LOOKS, PALM_CLOTHES), "bighands": ("k", BIG, ROOMS, LOOKS),
        "blend": ("b", WEBCAM, BLEND_ROOMS, LOOKS, BLEND_CLOTHES), "far": ("r", FAR, ROOMS, LOOKS),
        "selfie": ("v", SELFIE, SELFIE_ROOMS, SELFIE_LOOKS, SELFIE_CLOTHES)}


def prompt(name, index):
    _, scenes, rooms, looks, *clothes = SETS[name]
    clothes = clothes[0] if clothes else CLOTHES
    rng = random.Random(index)
    _, framing, actions = rng.choices(scenes, weights=[s[0] for s in scenes])[0]
    who = rng.choice(PEOPLE)
    origin = rng.choice(ORIGINS)
    article = "an" if origin[0] in "AEIOU" else "a"
    extra = rng.choice(EXTRAS)
    return (f"{rng.choice(looks)}. {article} {origin} {who} in {rng.choice(clothes)}{', ' + extra if extra else ''}, {framing}, "
            f"{rng.choice(actions)}, in {rng.choice(rooms)}. Natural skin, realistic hands with five fingers, candid, unposed.")


def main(argv):
    name, start, count = argv[0], int(argv[1]), int(argv[2])
    batch = int(argv[3]) if len(argv) > 3 else 4
    prefix = SETS[name][0]
    width, height = (480, 640) if name in PORTRAIT else (640, 480)
    out = ORG / ".cache/train-out/gen" / name
    out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(start, start + count) if not (out / f"{prefix}{i:05d}.jpg").exists()]
    if not todo:
        print("nothing to do", flush=True)
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    sys.path.append(str(GEN_ROOT / "site"))
    import torch
    from diffusers import Flux2KleinPipeline

    t0 = time.time()
    chunk = int(argv[4]) if len(argv) > 4 else len(todo)
    load = lambda **skip: Flux2KleinPipeline.from_pretrained(GEN_ROOT / "model", dtype=torch.bfloat16, **skip).to("mps")
    pipe = None if len(argv) > 4 else load()
    done = 0
    for c in range(0, len(todo), chunk):
        part = todo[c:c + chunk]
        embeds = {}
        if len(argv) > 4:
            pipe = load(transformer=None, vae=None)
            with torch.no_grad():
                for k in range(0, len(part), batch):
                    idx = part[k:k + batch]
                    embeds[idx[0]] = pipe.encode_prompt([prompt(name, i) for i in idx], device="mps")[0].cpu()
            del pipe
            gc.collect()
            torch.mps.empty_cache()
            pipe = load(text_encoder=None, tokenizer=None)
        pipe.set_progress_bar_config(disable=True)
        print(f"loaded {time.time() - t0:.0f}s, {len(todo) - done} to do", flush=True)
        for k in range(0, len(part), batch):
            idx = part[k:k + batch]
            prompts = [prompt(name, i) for i in idx]
            gens = [torch.Generator("cpu").manual_seed(i) for i in idx]
            text = {"prompt_embeds": embeds[idx[0]].to("mps")} if embeds else {"prompt": prompts}
            images = pipe(**text, height=height, width=width, num_inference_steps=4, guidance_scale=1.0, generator=gens).images
            with open(out / "manifest.jsonl", "a") as f:
                for i, p, im in zip(idx, prompts, images):
                    im.save(out / f"{prefix}{i:05d}.jpg", quality=92)
                    f.write(json.dumps({"index": i, "seed": i, "prompt": p}) + "\n")
                    f.flush()
            done += len(idx)
            if done % 40 < batch:
                print(f"{done}/{len(todo)} {(time.time() - t0) / done:.2f}s/image", flush=True)
        if len(argv) > 4:
            del pipe
            gc.collect()
            torch.mps.empty_cache()
    print("done", flush=True)
