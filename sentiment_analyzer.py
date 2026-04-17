"""
Sentiment Analysis Mini Project
TechX AI Engineering Basics Assignment
Author: Divya Nallapaneni
"""

from textblob import TextBlob


def analyze_sentiment(text):
    """
    Analyze the sentiment of a given text input.

    Args:
        text: The input to analyze (should be a non-empty string)

    Returns:
        dict with keys: sentiment, polarity, subjectivity, error (if any)
    """
    # Input validation: non-string input
    if not isinstance(text, str):
        return {
            "sentiment": None,
            "polarity": None,
            "subjectivity": None,
            "error": f"Invalid input: expected a string, got {type(text).__name__}"
        }

    # Input validation: empty string
    if text.strip() == "":
        return {
            "sentiment": None,
            "polarity": None,
            "subjectivity": None,
            "error": "Invalid input: text cannot be empty"
        }

    # TextBlob analysis
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity        # Range: -1.0 (negative) to +1.0 (positive)
    subjectivity = blob.sentiment.subjectivity  # Range: 0.0 (objective) to 1.0 (subjective)

    # Classify sentiment based on polarity thresholds
    if polarity > 0.05:
        sentiment = "Positive"
    elif polarity < -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {
        "sentiment": sentiment,
        "polarity": round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "error": None
    }


def run_tests():
    """Run the 12-sentence test suite and print a formatted report."""

    test_cases = [
        # --- Positive (4) ---
        {"text": "I absolutely love this product, it has changed my life for the better!", "expected": "Positive"},
        {"text": "The customer service was outstanding and the team was incredibly helpful.", "expected": "Positive"},
        {"text": "What a beautiful day — the sunshine and fresh air make everything perfect.", "expected": "Positive"},
        {"text": "I'm so proud of how far this project has come; the results are brilliant.", "expected": "Positive"},

        # --- Negative (4) ---
        {"text": "This is the worst experience I have ever had. Absolutely terrible service.", "expected": "Negative"},
        {"text": "I am deeply disappointed with the quality; it broke after just one use.", "expected": "Negative"},
        {"text": "The food was disgusting and the restaurant staff were rude and unhelpful.", "expected": "Negative"},
        {"text": "I regret buying this — it is a waste of money and completely useless.", "expected": "Negative"},

        # --- Neutral (4) ---
        {"text": "The meeting is scheduled for Tuesday at 3 PM in the main conference room.", "expected": "Neutral"},
        {"text": "The report contains data from the last three fiscal quarters.", "expected": "Neutral"},
        {"text": "She walked to the library and returned the books she had borrowed.", "expected": "Neutral"},
        {"text": "The software update will be released next month according to the roadmap.", "expected": "Neutral"},
    ]

    print("=" * 72)
    print("  SENTIMENT ANALYSIS TEST REPORT — TechX AI Engineering Assignment")
    print("  Model: TextBlob  |  Author: Divya Nallapaneni")
    print("=" * 72)

    correct = 0
    results = []

    for i, case in enumerate(test_cases, 1):
        result = analyze_sentiment(case["text"])
        predicted = result["sentiment"]
        expected = case["expected"]
        match = predicted == expected
        if match:
            correct += 1
        status = "✓ PASS" if match else "✗ FAIL"

        results.append({**case, **result, "match": match, "status": status})

        short_text = case["text"][:55] + "..." if len(case["text"]) > 55 else case["text"]
        print(f"\n[{i:02d}] {short_text}")
        print(f"     Expected : {expected:<10}  Predicted : {predicted:<10}  {status}")
        print(f"     Polarity : {result['polarity']:+.4f}   Subjectivity: {result['subjectivity']:.4f}")

    total = len(test_cases)
    accuracy = correct / total * 100

    print("\n" + "=" * 72)
    print(f"  SUMMARY:  {correct}/{total} correct  |  Accuracy: {accuracy:.1f}%")
    print("=" * 72)

    # --- Analysis of uncertain / incorrect predictions ---
    print("""
ANALYSIS OF UNCERTAIN / INCORRECT PREDICTIONS
----------------------------------------------

TextBlob assigns polarity by averaging the polarity scores of individual
words using its internal lexicon. This creates two common failure modes:

1. Factual / declarative neutral sentences that contain opinion-loaded words
   Example: "The report contains data from the last three fiscal quarters."
   TextBlob may score words like "fiscal" or "last" slightly, nudging the
   polarity away from 0. Because the threshold is ±0.05, very slight shifts
   can accidentally flip a true neutral into Positive or Negative.
   Mitigation: A wider neutral band (±0.10) or a context-aware model (e.g.,
   VADER or a fine-tuned transformer) handles declarative language better.

2. Subtle or implicit negative sentiment
   Example: "I regret buying this — it is a waste of money and completely useless."
   Words like "regret" carry strong negative weight in the lexicon, so this
   usually scores correctly. However, sarcasm or domain-specific negativity
   (e.g., "The stock declined slightly") is often missed entirely.
   Mitigation: Aspect-based sentiment models or training on domain corpora
   significantly improve recall on implicit negativity.

Overall, TextBlob is fast and dependency-light but is a bag-of-words model
with no awareness of sentence structure, negation scope, or context beyond
individual word scores.
""")

    return results


def validate_edge_cases():
    """Demonstrate input validation on invalid inputs."""
    print("\nEDGE CASE / VALIDATION CHECKS")
    print("-" * 40)

    edge_cases = [
        "",               # Empty string
        "   ",            # Whitespace only
        12345,            # Integer
        None,             # NoneType
        ["a", "list"],    # List
    ]

    for case in edge_cases:
        result = analyze_sentiment(case)
        print(f"  Input : {repr(case)}")
        print(f"  Error : {result['error']}\n")


if __name__ == "__main__":
    run_tests()
    validate_edge_cases()
