
# Manual integration test runner — hits a live API and records results.
# Usage: python scripts/run_integration_tests.py --url http://localhost:8000

import argparse
import json
import time
from datetime import datetime

import httpx

TEST_QUERIES = [
    "How do I read a CSV file using pandas in Python?",
    "What is the difference between a list and a tuple in Python?",
    "How do I handle exceptions in Python?",
    "Explain Python decorators with an example.",
    "How do I merge two dictionaries in Python?",
    "What is the GIL in Python and how does it affect multithreading?",
    "How do I use list comprehensions in Python?",
    "How do I connect to a PostgreSQL database using psycopg2?",
    "What are Python generators and when should I use them?",
    "How do I sort a list of dictionaries by a specific key?",
    "asdfjklqwerty123 not a real python question xyzabcdef"
]


def run_tests(base_url: str) -> list[dict]:
    results = []
    client = httpx.Client(timeout=60.0)

    health = client.get(f"{base_url}/health")
    print(f"Health check: {health.json()}\n")

    for i, question in enumerate(TEST_QUERIES, 1):
        print(f"[{i}/{len(TEST_QUERIES)}] {question}")
        start = time.time()

        try:
            resp = client.post(f"{base_url}/ask", json={"question": question})
            elapsed = round(time.time() - start, 2)

            if resp.status_code == 200:
                data = resp.json()
                result = {
                    "query": question,
                    "status": "pass",
                    "answer_preview": data["answer"][:300],
                    "sources_count": len(data["sources"]),
                    "latency_s": elapsed,
                    "model": data["model"],
                }
                print(f"  ✓ ({elapsed}s) — {len(data['sources'])} sources")
                print(f"  Answer: {data['answer'][:200]}...\n")
            else:
                result = {
                    "query": question,
                    "status": "fail",
                    "error": resp.text,
                    "latency_s": elapsed,
                }
                print(f"  ✗ HTTP {resp.status_code}: {resp.text}\n")

        except Exception as e:
            elapsed = round(time.time() - start, 2)
            result = {"query": question, "status": "error", "error": str(e), "latency_s": elapsed}
            print(f"  ✗ Exception: {e}\n")

        results.append(result)

    client.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--output", default="test_results.json")
    args = parser.parse_args()

    print(f"Running integration tests against {args.url}\n{'='*60}\n")
    results = run_tests(args.url)

    passed = sum(1 for r in results if r["status"] == "pass")
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{len(results)} passed")

    avg_latency = sum(r["latency_s"] for r in results) / len(results)
    print(f"Avg latency: {avg_latency:.2f}s")

    output = {
        "timestamp": datetime.utcnow().isoformat(),
        "base_url": args.url,
        "summary": {"total": len(results), "passed": passed, "avg_latency_s": avg_latency},
        "results": results,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
