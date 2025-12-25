import random
import pandas as pd
import os
from tqdm import tqdm

# ----------------------------------------------------------
# 10 disease classes
# ----------------------------------------------------------
CLASSES = {
    "tomato_early_blight": [
        "brown concentric ring lesions on older leaves",
        "yellowing around target-like necrotic spots",
        "dry papery leaf patches with irregular edges",
        "rapid defoliation starting from lower canopy"
    ],
    "tomato_late_blight": [
        "water-soaked grey blotches spreading rapidly",
        "oily lesions with white fungal growth underside",
        "entire leaf turns dark brown overnight",
        "stem lesions appearing as black greasy streaks"
    ],
    "tomato_leaf_curl_virus": [
        "upward leaf curling with pale mosaic patterns",
        "stunted top growth with brittle young leaves",
        "yellow leaf margins and distorted foliage",
        "vein clearing and severe curling on new shoots"
    ],
    "potato_early_blight": [
        "brown lesions with concentric rings on older leaves",
        "chlorosis around necrotic spots on lower canopy",
        "premature leaf drop with dry lesions",
        "dark early lesions expanding slowly"
    ],
    "potato_late_blight": [
        "collapsed water-soaked leaf areas",
        "rapid blackening of entire foliage",
        "white mold-like growth on underside of leaves",
        "large irregular greasy dark patches"
    ],
    "grape_black_rot": [
        "small brown leaf spots turning black with rings",
        "black shriveled berries forming mummies",
        "tan circular lesions with dark margins",
        "powdery dots forming black pycnidia"
    ],
    "apple_scab": [
        "olive-green velvety spots on young leaves",
        "brown corky lesions on fruits",
        "leaf deformation with dark velvety growth",
        "irregular olive blotches expanding under moisture"
    ],
    "apple_cedar_rust": [
        "bright orange spots with raised centers",
        "yellow-orange circular lesions with tubes",
        "rust-colored pustules on leaf underside",
        "gelatinous orange horns on fruit and leaves"
    ],
    "pepper_bacterial_spot": [
        "small water-soaked spots that turn brown",
        "yellow halos around bacterial lesions",
        "rough scabby patches on fruits",
        "leaf spots becoming black and angular"
    ],
    "corn_leaf_blight": [
        "elongated tan lesions with dark borders",
        "parallel streaks running along leaf veins",
        "rapid necrosis from leaf tip downward",
        "cigar-shaped blight spots expanding quickly"
    ]
}

# ----------------------------------------------------------
# Text variation wrapper
# ----------------------------------------------------------
def random_wrap(symptom):
    patterns = [
        f"Observed symptoms include {symptom}.",
        f"The plant shows {symptom}.",
        f"Notable issue: {symptom}.",
        f"Detected: {symptom}.",
        f"Primary symptom: {symptom}. Additional decline noted.",
        f"Clear manifestation: {symptom}, progressing across foliage."
    ]
    return random.choice(patterns)

# ----------------------------------------------------------
# Build dataset
# ----------------------------------------------------------
def build_dataset(output_path="data/text_symptoms_10.csv", samples_per_class=1200):

    os.makedirs("data", exist_ok=True)

    records = []

    for cls, symptoms in tqdm(CLASSES.items(), desc="Generating dataset"):
        for _ in range(samples_per_class):
            s = random.choice(symptoms)
            text = random_wrap(s)
            records.append({"text": text, "label": cls})

    df = pd.DataFrame(records)

    # Shuffle for better model generalization
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Save
    df.to_csv(output_path, index=False)

    print(f"\n✔ Dataset generated: {output_path}")
    print("✔ Shape:", df.shape)
    return df


if __name__ == "__main__":
    build_dataset()
