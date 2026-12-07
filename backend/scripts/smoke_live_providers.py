"""
Opt-in live LLM provider smoke test.
Does NOT execute any paid API calls unless --run is explicitly passed.
"""
import argparse
import os
import sys
from dotenv import load_dotenv

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def main():
    parser = argparse.ArgumentParser(description="Opt-in live LLM provider smoke test.")
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--run", action="store_true", help="Actually execute live inference.")
    args = parser.parse_args()

    load_dotenv()
    if not args.run:
        print("DRY RUN: Pass --run to execute a live API call.")
        print(f"Configured provider={args.provider}, max_tokens={args.max_tokens}")
        return

    if args.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("PRIMARY_LLM_MODEL", "gemini-3.5-flash"),
            google_api_key=os.getenv("GEMINI_API_KEY"),
            max_output_tokens=args.max_tokens,
            temperature=0.0,
        )
        for chunk in llm.stream("Reply with exactly: OK"):
            print(getattr(chunk, "content", ""), end="", flush=True)
        print()
    else:
        from query_engine import query_llm_groq
        print(query_llm_groq("Reply with exactly: OK", temperature=0.0))


if __name__ == "__main__":
    main()
