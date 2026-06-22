"""
ner.py — Named Entity Recognition using Hugging Face Transformers
Project 21: Create a Named Entity Recognition (NER) System using Transformers

Model used: dslim/bert-large-NER (fine-tuned BERT for NER on CoNLL-2003)
Entities detected: PERSON, ORGANIZATION, LOCATION, MISC, DATE/TIME

Run:
    python ner.py
    python ner.py --text "Elon Musk founded Tesla in California in 2003."
    python ner.py --conf 0.85       # only show high-confidence entities
    python ner.py --save            # save results to CSV
"""

import argparse
import os
import csv
import datetime
from transformers import pipeline

# ── Entity label colors for terminal output ──────────────────────────────────
ENTITY_COLORS = {
    "PER":  "\033[92m",   # Green   — Person
    "ORG":  "\033[94m",   # Blue    — Organization
    "LOC":  "\033[93m",   # Yellow  — Location
    "MISC": "\033[95m",   # Magenta — Miscellaneous
    "DATE": "\033[96m",   # Cyan    — Date/Time
}
RESET = "\033[0m"

ENTITY_LABELS = {
    "PER":  "PERSON",
    "ORG":  "ORGANIZATION",
    "LOC":  "LOCATION",
    "MISC": "MISCELLANEOUS",
}

NER_MODEL = "dslim/bert-large-NER"

# ── Load NER pipeline ─────────────────────────────────────────────────────────
def load_ner_pipeline(model_name: str = NER_MODEL):
    """Load the Hugging Face NER pipeline (downloads model on first run)."""
    print(f"⚙️  Loading NER model: {model_name} …")
    ner = pipeline("ner", model=model_name, grouped_entities=True)
    print("   ✅ Model loaded successfully.\n")
    return ner


# ── Entity extraction ─────────────────────────────────────────────────────────
def extract_entities(
    text: str,
    ner_pipeline,
    conf_threshold: float = 0.0,
) -> list[dict]:
    """
    Extract named entities from text, filter by confidence threshold.
    Returns a list of dicts: {word, entity_group, score}
    """
    raw_results = ner_pipeline(text)
    entities = []
    for ent in raw_results:
        if ent["score"] >= conf_threshold:
            entities.append({
                "word":         ent["word"],
                "entity_group": ent["entity_group"],
                "label":        ENTITY_LABELS.get(ent["entity_group"], ent["entity_group"]),
                "score":        round(float(ent["score"]), 4),
            })
    return entities


# ── Pretty printing ───────────────────────────────────────────────────────────
def print_entities(text: str, entities: list[dict]):
    """Print detected entities with colored labels."""
    print(f"\n{'─' * 60}")
    print(f"  📝 Text: {text[:90]}{'…' if len(text) > 90 else ''}")
    print(f"  {'─' * 58}")

    if not entities:
        print("  ⚠️  No entities detected.\n")
        return

    # Group by entity type for cleaner display
    grouped: dict[str, list] = {}
    for ent in entities:
        grp = ent["entity_group"]
        grouped.setdefault(grp, []).append(ent)

    for grp, ents in grouped.items():
        color = ENTITY_COLORS.get(grp, "")
        label = ENTITY_LABELS.get(grp, grp)
        print(f"\n  {color}● {label}{RESET}")
        for ent in ents:
            bar = "█" * int(ent["score"] * 20)
            print(f"      {ent['word']:<30}  {ent['score']:.2%}  {bar}")

    print(f"{'─' * 60}\n")


def highlight_entities(text: str, entities: list[dict]) -> str:
    """
    Return the original text with entities wrapped in colored ANSI codes.
    """
    highlighted = text
    # Replace longest matches first to avoid partial overwrites
    sorted_ents = sorted(entities, key=lambda e: len(e["word"]), reverse=True)
    for ent in sorted_ents:
        color = ENTITY_COLORS.get(ent["entity_group"], "")
        highlighted = highlighted.replace(
            ent["word"],
            f"{color}[{ent['word']}]{RESET}",
            1,
        )
    return highlighted


# ── CSV export ────────────────────────────────────────────────────────────────
def save_to_csv(text: str, entities: list[dict], filepath: str = "ner_results.csv"):
    """Append NER results to a CSV file."""
    file_exists = os.path.exists(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "text", "entity", "type", "confidence"]
        )
        if not file_exists:
            writer.writeheader()
        for ent in entities:
            writer.writerow({
                "timestamp":  datetime.datetime.now().isoformat(),
                "text":       text[:100],
                "entity":     ent["word"],
                "type":       ent["label"],
                "confidence": ent["score"],
            })
    print(f"  💾 Saved to {filepath}")


# ── Demo sentences ────────────────────────────────────────────────────────────
DEMO_TEXTS = [
    "Elon Musk founded Tesla in California in 2003.",
    "Barack Obama served as the 44th President of the United States.",
    "Apple was founded by Steve Jobs and Steve Wozniak in Cupertino.",
    "The Eiffel Tower is located in Paris and was built in 1889.",
    "Microsoft announced a partnership with OpenAI at their Seattle headquarters.",
    "Marie Curie won the Nobel Prize in Physics in 1903 and Chemistry in 1911.",
    "Amazon Web Services is a subsidiary of Amazon.com, headquartered in Seattle, Washington.",
    "The Olympic Games 2024 were held in Paris, France.",
]


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="NER System — Project 21")
    parser.add_argument("--text",  type=str,  help="Single text to analyze")
    parser.add_argument("--conf",  type=float, default=0.80, help="Confidence threshold (default: 0.80)")
    parser.add_argument("--save",  action="store_true",      help="Save results to ner_results.csv")
    parser.add_argument("--model", type=str, default=NER_MODEL, help="Hugging Face NER model name")
    args = parser.parse_args()

    print("=" * 60)
    print("  🏷️  AI Intern – Project 21")
    print("  Named Entity Recognition using Transformers")
    print("=" * 60)

    ner = load_ner_pipeline(args.model)

    if args.text:
        entities = extract_entities(args.text, ner, conf_threshold=args.conf)
        print_entities(args.text, entities)
        print(f"\n  🎨 Highlighted: {highlight_entities(args.text, entities)}")
        if args.save:
            save_to_csv(args.text, entities)
        return

    # ── Demo run ──────────────────────────────────────────────────────────
    print(f"\n📌 Demo — Analyzing {len(DEMO_TEXTS)} sample sentences:\n")
    for text in DEMO_TEXTS:
        entities = extract_entities(text, ner, conf_threshold=args.conf)
        print_entities(text, entities)
        print(f"  🎨 {highlight_entities(text, entities)}\n")
        if args.save:
            save_to_csv(text, entities)

    if args.save:
        print(f"\n💾 All results saved → ner_results.csv")

    # ── Interactive loop ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  💬 Enter text to extract entities  (type 'exit' to quit)")
    print("=" * 60 + "\n")

    while True:
        text = input("Enter text: ").strip()
        if not text:
            continue
        if text.lower() == "exit":
            print("Goodbye! 👋")
            break

        entities = extract_entities(text, ner, conf_threshold=args.conf)
        print_entities(text, entities)
        print(f"  🎨 {highlight_entities(text, entities)}\n")

        if args.save:
            save_to_csv(text, entities)


if __name__ == "__main__":
    main()
