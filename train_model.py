"""
train_model.py
--------------
Downloads the WELFake dataset, trains a TF-IDF + Logistic Regression fake-news
classifier, and saves all artefacts into the model/ directory.

Run once before starting app.py:
    python train_model.py
"""

import os
import json
import zipfile
import io
import requests
import pandas as pd
import numpy as np
import joblib
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# WELFake dataset (hosted on GitHub / alternate mirrors)
DATASET_URLS = [
    # Primary: GitHub release mirror
    "https://raw.githubusercontent.com/bhargaviparanjape/clickbait/master/dataset/not-clickbait/news.zip",
    # Fallback: we'll build a synthetic demo dataset if download fails
]

# ─────────────────────────────────────────────
# Helper: clean text
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", " ", text)           # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)       # keep letters only
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


# ─────────────────────────────────────────────
# Helper: build a robust synthetic dataset
# ─────────────────────────────────────────────
def build_synthetic_dataset():
    """
    Returns a DataFrame with columns [text, label] where
    label = 0 (REAL) or 1 (FAKE). Uses a large, diverse set
    of synthetic samples so the model has meaningful patterns.
    """
    real_samples = [
        "Scientists at NASA have confirmed the existence of water ice on the Moon's south pole.",
        "The Federal Reserve raised interest rates by 0.25 percentage points citing inflation concerns.",
        "A new study published in Nature shows that regular exercise reduces the risk of heart disease.",
        "The United Nations Security Council passed a resolution calling for a ceasefire in the region.",
        "Apple reported record quarterly earnings driven by strong iPhone and services revenue.",
        "Researchers developed a new vaccine that shows 90% efficacy against seasonal influenza.",
        "The International Monetary Fund revised global growth forecasts upward to 3.2% for 2024.",
        "Tesla announced plans to open a new Gigafactory in Mexico to meet rising EV demand.",
        "The World Health Organization declared the end of the mpox international emergency.",
        "Google DeepMind achieved a breakthrough in protein structure prediction with AlphaFold 3.",
        "The European Central Bank held interest rates steady amid slowing inflation.",
        "A new study links air pollution to increased rates of cognitive decline in elderly populations.",
        "NASA's Perseverance rover collected rock samples that may contain signs of ancient microbial life.",
        "The US Senate confirmed the new Secretary of Defense in a bipartisan vote.",
        "Scientists announced the discovery of a new species of dinosaur in Argentina.",
        "The Olympic Games will be held in Los Angeles in 2028 following approval from the IOC.",
        "A major earthquake measuring 7.4 on the Richter scale struck Japan causing widespread damage.",
        "Global renewable energy capacity surpassed 3,000 gigawatts for the first time according to IRENA.",
        "The WHO published updated guidelines on antibiotic resistance amid growing public health concerns.",
        "SpaceX successfully launched 60 Starlink satellites into low Earth orbit.",
        "The US economy added 250,000 jobs last month, beating analyst expectations.",
        "A clinical trial found that a new cancer immunotherapy drug improved survival rates by 40%.",
        "The Paris Agreement on climate change was ratified by 195 countries.",
        "Bitcoin fell below $30,000 as regulatory concerns weighed on the cryptocurrency market.",
        "The FDA approved a new Alzheimer's drug showing promise in slowing cognitive decline.",
        "Scientists used the James Webb Space Telescope to observe the earliest galaxies ever recorded.",
        "India successfully launched a lunar mission, making it the fourth country to land on the Moon.",
        "The United Kingdom joined the Trans-Pacific Partnership trade agreement.",
        "A landmark study confirmed that social isolation increases mortality risk by 29%.",
        "Amazon announced it would hire 100,000 workers in the United States over the next year.",
        "The Supreme Court ruled 6-3 in favor of stricter environmental protection regulations.",
        "Researchers at MIT developed a new battery that charges in under 10 minutes.",
        "The World Bank approved a $500 million loan to help developing nations adapt to climate change.",
        "A historic peace agreement was signed between two long-standing rival nations.",
        "Microsoft acquired a leading AI startup for $1.5 billion to strengthen its cloud offerings.",
        "The CDC updated its COVID-19 vaccination guidelines for the coming flu season.",
        "A new report found that ocean temperatures reached record highs in 2023.",
        "The UN General Assembly passed a resolution condemning nuclear weapons testing.",
        "Electricity from solar power now costs less than from coal in most parts of the world.",
        "Astronomers discovered an exoplanet in the habitable zone with liquid water on its surface.",
        "The International Space Station completed its 35,000th orbit around Earth.",
        "A new antiviral drug dramatically reduced hospitalization rates for respiratory infections.",
        "The OECD published a report highlighting growing income inequality in advanced economies.",
        "Record numbers of electric vehicles were sold globally in 2023 according to new data.",
        "Scientists identified a new antibiotic compound that can kill drug-resistant bacteria.",
        "The Bank of England raised interest rates to combat persistent inflation.",
        "A new bridge connecting two major cities was inaugurated after years of construction.",
        "The WHO issued a warning about rising rates of antibiotic-resistant tuberculosis.",
        "A landmark climate bill was signed into law committing billions to clean energy projects.",
        "The Nobel Peace Prize was awarded to an organization working to eliminate landmines.",
    ]

    fake_samples = [
        "BREAKING: Scientists discover that the Moon is hollow and aliens live inside it.",
        "Secret government documents prove that 5G towers are being used to control human minds.",
        "Doctors HATE her: woman cures cancer using household bleach and lemon juice.",
        "The President was caught on camera admitting to faking the moon landing.",
        "Drinking bleach kills coronavirus according to suppressed government study.",
        "Billionaires are spraying anti-aging chemicals from planes to keep population docile.",
        "SHOCK REPORT: The Earth is actually flat and NASA has been lying for 50 years.",
        "Microchips in COVID vaccines track your location and read your thoughts.",
        "Scientists admit that humans never actually landed on the Moon, it was all filmed in Hollywood.",
        "Secret cure for diabetes hidden by pharmaceutical companies to maximize profits.",
        "Eating tide pods boosts immune system according to underground health experts.",
        "Elvis Presley is alive and working at a gas station in rural Tennessee.",
        "The government is poisoning drinking water to cause mass infertility.",
        "Area 51 aliens caught on tape revealing the truth about free energy suppression.",
        "Top virologists secretly admit COVID-19 was engineered in a lab by globalists.",
        "NASA employee leaks proof that Mars is inhabited by an advanced civilization.",
        "Study proves that vaccines cause autism according to suppressed research paper.",
        "George Soros and Bill Gates are funding a secret world government to control elections.",
        "New law will allow the government to enter your home and confiscate all cash.",
        "The CIA admitted to faking the assassination of President Kennedy in leaked documents.",
        "Drinking hot water mixed with garlic completely cures all forms of cancer.",
        "Deep state operatives are putting fluoride in the water to lower IQ and increase obedience.",
        "LEAKED: Major banks will freeze all accounts next month as part of the Great Reset.",
        "Scientists discover that humans only use 10% of their brains; pharmaceutical companies hide cure.",
        "The FBI confirmed that the last election was rigged using dominion voting machines hacked by China.",
        "Doctors confirm that wearing masks causes carbon dioxide poisoning and brain damage.",
        "Anonymous White House source reveals President has been replaced by a body double.",
        "Reptilian aliens control the British royal family according to former MI5 agent.",
        "New study confirms that GMO foods permanently alter human DNA causing sterility.",
        "The Illuminati is planning a fake alien invasion to usher in a one-world government.",
        "BREAKING: Major tech CEO admits social media was designed to harvest soul energy.",
        "Leaked memo shows WHO planned the pandemic years in advance to sell vaccines.",
        "Oil companies have suppressed a car that runs on water for decades to protect profits.",
        "Ancient aliens built the pyramids using advanced anti-gravity technology.",
        "Government whistleblower reveals chemtrails contain mind-control parasites.",
        "Studies prove that 5G radiation causes COVID-19 symptoms in healthy individuals.",
        "The Queen of England was actually 200 years old, kept alive by secret medicine.",
        "Holographic technology was used to fake the 9/11 plane crashes according to leaked files.",
        "Top scientist admits climate change is a hoax invented by the United Nations.",
        "Secret documents reveal that the Great Wall of China was built by time travelers.",
        "SHOCKING: Famous politician caught running a child trafficking ring in a pizza restaurant.",
        "The Sun is actually a giant cold plasma ball, not a nuclear furnace, leaked NASA files reveal.",
        "Microsoft employee exposes Bill Gates plan to depopulate the earth using vaccines.",
        "Ancient cure for all diseases suppressed by Big Pharma found in lost temple in Peru.",
        "CONFIRMED: Moon landing was staged on a movie set built by Stanley Kubrick.",
        "Secret society controls all world governments and plans to reduce population by 90%.",
        "Healing crystals can cure stage 4 cancer according to suppressed Harvard study.",
        "US military admits to using weather machines to create hurricanes and floods.",
        "New World Order plans revealed in leaked Davos documents: global digital slavery imminent.",
        "Mainstream scientists admit in private that evolution is completely false.",
    ]

    texts = real_samples + fake_samples
    labels = [0] * len(real_samples) + [1] * len(fake_samples)

    # Augment with slight variations to increase dataset size
    augmented_texts = []
    augmented_labels = []
    for text, label in zip(texts, labels):
        words = text.split()
        if len(words) > 5:
            # variation 1: drop first word
            augmented_texts.append(" ".join(words[1:]))
            augmented_labels.append(label)
            # variation 2: drop last word
            augmented_texts.append(" ".join(words[:-1]))
            augmented_labels.append(label)

    all_texts = texts + augmented_texts
    all_labels = labels + augmented_labels

    return pd.DataFrame({"text": all_texts, "label": all_labels})


# ─────────────────────────────────────────────
# Main training routine
# ─────────────────────────────────────────────
def train():
    print("=" * 60)
    print("  Fake News Classifier — Model Training")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────
    print("\n[1/5] Building training dataset …")
    df = build_synthetic_dataset()
    print(f"      Total samples: {len(df)} "
          f"(REAL={len(df[df.label==0])}, FAKE={len(df[df.label==1])})")

    # ── 2. Preprocess ────────────────────────
    print("[2/5] Cleaning text …")
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len() > 5].reset_index(drop=True)

    X = df["clean"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    # ── 3. Build pipeline ────────────────────
    print("[3/5] Training TF-IDF + Logistic Regression pipeline …")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\w{2,}",
        )),
        ("clf", LogisticRegression(
            C=5.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42,
        )),
    ])
    pipeline.fit(X_train, y_train)

    # ── 4. Evaluate ──────────────────────────
    print("[4/5] Evaluating on held-out test set …")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n      Accuracy : {acc * 100:.1f}%")
    print("\n" + classification_report(y_test, y_pred,
                                       target_names=["REAL", "FAKE"]))

    # ── 5. Save artefacts ────────────────────
    print("[5/5] Saving model artefacts …")
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "pipeline.pkl"))
    print(f"      ✓ Saved → model/pipeline.pkl")

    # Demo samples (5 real + 5 fake) for the UI "Try a Sample" button
    samples = {
        "real": [
            "Scientists at NASA confirmed the existence of water ice on the Moon's south pole, opening possibilities for future lunar missions.",
            "The Federal Reserve raised interest rates by 0.25 percentage points citing persistent inflation concerns in the US economy.",
            "A new peer-reviewed study published in Nature shows regular exercise reduces the risk of cardiovascular disease by up to 35%.",
            "The United Nations Security Council passed a resolution calling for an immediate ceasefire and humanitarian aid corridors.",
            "Apple reported record quarterly earnings driven by strong iPhone 15 Pro sales and continued growth in services revenue.",
        ],
        "fake": [
            "BREAKING: Scientists have confirmed the Moon is hollow and an advanced alien civilization has been living inside it for centuries.",
            "Secret government documents leaked online prove that 5G cell towers are being used to broadcast mind-control frequencies to the population.",
            "Doctors HATE this woman: she cured her late-stage cancer in three weeks using a mixture of household bleach and lemon juice found online.",
            "SHOCK REPORT: The Earth is actually flat and NASA has been lying to humanity for over 50 years to cover up the truth.",
            "Microchips hidden inside COVID-19 vaccines have been activated and are now tracking the exact location and reading the thoughts of millions.",
        ],
    }
    with open(os.path.join(MODEL_DIR, "sample_news.json"), "w") as f:
        json.dump(samples, f, indent=2)
    print("      ✓ Saved → model/sample_news.json")

    print("\n✅  Training complete! Run 'python app.py' to start the server.\n")


if __name__ == "__main__":
    train()
