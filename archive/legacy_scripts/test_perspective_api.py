import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_env(env_path: Path) -> dict:
    """Simple parser for .env files."""
    env_vars = {}
    if not env_path.exists():
        return env_vars
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                env_vars[key.strip()] = val.strip().strip("'\"")
    return env_vars


def analyze_comment(text: str, api_key: str, requested_attributes=None) -> dict:
    """Send a comment to Perspective API for analysis."""
    if requested_attributes is None:
        requested_attributes = [
            "TOXICITY",
            "SEVERE_TOXICITY",
            "INSULT",
            "PROFANITY",
            "THREAT",
            "IDENTITY_ATTACK",
        ]

    url = f"https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key={api_key}"

    payload = {
        "comment": {"text": text},
        "languages": ["en"],
        "requestedAttributes": {attr: {} for attr in requested_attributes},
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    repo_root = Path(__file__).resolve().parent
    env_vars = load_env(repo_root / ".env")

    api_key = os.environ.get("PERSPECTIVE_API_KEY") or env_vars.get("PERSPECTIVE_API_KEY")

    if not api_key:
        print("[ERROR] PERSPECTIVE_API_KEY not found in environment or .env file.")
        return

    # Mask key for safe printing
    masked_key = api_key[:6] + "..." + api_key[-4:] if len(api_key) > 10 else "***"
    print(f"Loaded PERSPECTIVE_API_KEY: {masked_key}")
    print("Testing Perspective API connection...\n" + "=" * 60)

    test_samples = [
        "This is a wonderful and informative research project, thank you for sharing!",
        "You are so stupid and I hate everything about this.",
        "Breaking news: The state department announced new public health guidelines today.",
    ]

    for i, text in enumerate(test_samples, start=1):
        print(f"\n[Test {i}/{len(test_samples)}]")
        print(f"Input text: \"{text}\"")
        try:
            start_t = time.perf_counter()
            result = analyze_comment(text, api_key)
            elapsed = time.perf_counter() - start_t

            print(f"Status: SUCCESS ({elapsed:.2f}s response time)")
            attr_scores = result.get("attributeScores", {})
            print("Scores:")
            for attr, data in sorted(attr_scores.items()):
                summary_score = data.get("summaryScore", {}).get("value", 0.0)
                print(f"  - {attr:<18}: {summary_score:.4f}")

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            print(f"Status: HTTP ERROR {e.code} - {e.reason}")
            print(f"Error details: {error_body}")
        except Exception as e:
            print(f"Status: UNEXPECTED ERROR - {e}")

        # Rate limiting: 60 RPM limit -> sleep 1.1s between consecutive calls
        if i < len(test_samples):
            print("Sleeping for 1.1 seconds (rate limit: 60 RPM)...")
            time.sleep(1.1)

    print("\n" + "=" * 60)
    print("Perspective API test completed.")


if __name__ == "__main__":
    main()
