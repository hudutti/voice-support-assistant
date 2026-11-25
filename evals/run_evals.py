"""Tiny eval harness: run cases through the pipeline, report accuracy."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import services  # noqa: E402


async def main():
    cases = json.loads((Path(__file__).parent / "cases.json").read_text())
    ok = 0
    for c in cases:
        intent = await services.classify_intent(c["text"])
        reply = await services.generate_reply(c["text"], intent)
        passed = intent == c["intent"] and c["must_contain"].lower() in reply.lower()
        ok += passed
        print("PASS" if passed else "FAIL", c["text"])
    print(f"{ok}/{len(cases)} passed")
    sys.exit(0 if ok == len(cases) else 1)


asyncio.run(main())
