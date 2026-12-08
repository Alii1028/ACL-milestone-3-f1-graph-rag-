"""
Terminal test for the LLM layer.

A question goes through Member 1's preprocessing and Member 2's retriever,
then all three Groq models answer from the same rows.

    python -m llm.ask --source csv --shot both "How many wins did Hamilton have in 2020?"
    python -m llm.ask --source neo4j --method rules
    python -m llm.ask --version baseline

Commands while chatting: /zero  /few  /both  /cache  /quit

CSV mode is the temporary path. Neo4j mode needs config.txt.
GROQ_API_KEY lives in .env. Neither file is committed.

Owner: Member 3 - LLM layer
"""

import argparse
import sys

from evaluation.eval_retrieval import Session
from preprocessing.embedding_classifier import get_classifier
from retrieval.retriever import RetrievalError, Retriever, describe_block

from .answer import answer_all
from .client import MissingAPIKey, list_model_ids, load_api_key
from .csv_retriever import CsvRetriever
from .models import BY_ID, MODEL_IDS


def _configure_stdio():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _slot_text(slots):
    if not slots:
        return "(empty)"
    parts = []
    for key, value in slots.items():
        if isinstance(value, dict) and value.get("name"):
            shown = value["name"]
            if value.get("year"):
                shown = f"{shown} {value['year']}"
            parts.append(f"{key}={shown}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _print_retrieval(retrieval):
    if retrieval is None:
        print("Retrieval: not run")
        return
    if retrieval.get("refused"):
        print("Retrieval: refused (out of scope, no trace)")
        return
    if retrieval.get("empty"):
        print("Retrieval: no rows")
        print(retrieval.get("message"))
        return
    for block in retrieval.get("blocks") or []:
        status = "no rows" if block.get("empty") else f"{len(block.get('rows') or [])} row(s)"
        print(f"Retrieval: {block.get('template')} ({block.get('metric')}) - {status}")
        if block.get("empty"):
            print(block.get("message"))
        else:
            print(describe_block(block))


def _print_result(result, show_prompt):
    model_id = result.get("model_id")
    if model_id and model_id in BY_ID:
        spec = BY_ID[model_id]
        label = f"{spec['family']} {spec['size']} ({model_id})"
    elif model_id:
        label = model_id
    else:
        label = result.get("source") or "no model"
    prompting = result.get("prompting") or "no LLM call"
    print(f"\n--- {label} | {prompting} ---")
    print(result.get("answer"))
    if result.get("error"):
        print(result["error"])
    if result.get("source") == "llm":
        print(
            f"latency {result['latency_ms']} ms | "
            f"input tokens {result['input_tokens']} | "
            f"output tokens {result['output_tokens']}"
        )
    if show_prompt and result.get("prompt"):
        print("Prompt:")
        for message in result["prompt"]:
            print(f"[{message['role']}]")
            print(message["content"])


def run_question(session, retriever, question, shot, show_prompt, prompt_version="baseline"):
    analysis, check, slots = session.turn(question)
    print(f"\nQuestion: {question}")
    print(f"Intent: {analysis['intent']} | metric: {analysis.get('metric')} | "
          f"follow-up: {analysis.get('follow_up')} | low confidence: {analysis.get('low_confidence')}")
    print(f"Extracted entities: {_slot_text(slots)}")
    if not check.get("ok"):
        print(f"Clarification: {check.get('clarification')}")

    retrieval = None
    if check.get("ok") and not analysis.get("low_confidence"):
        try:
            retrieval = retriever.retrieve(analysis["intent"], check.get("metrics"), check.get("params"))
        except RetrievalError as exc:
            print(f"Neo4j error: {exc}")
            print("Check that Neo4j is running and config.txt has URI, USERNAME and PASSWORD.")
            return
    _print_retrieval(retrieval)

    styles = ["zero", "few"] if shot == "both" else [shot]
    for style in styles:
        few_shot = style == "few"
        results = answer_all(
            question, analysis, check, retrieval, slots,
            few_shot=few_shot, prompt_version=prompt_version,
        )
        if shot == "both" and results[0]["source"] not in ("llm", "fallback"):
            _print_result(results[0], show_prompt)
            print("(Same reply for zero-shot and few-shot: the model was not called.)")
            return
        if shot == "both":
            print(f"\n======== {style}-shot ========")
        for result in results:
            _print_result(result, show_prompt)


def open_retriever(source):
    """csv uses the temporary adapter. neo4j uses Member 2's Retriever unchanged."""
    if source == "csv":
        retriever = CsvRetriever()
        print("Retrieval: CSV files in data/ (preliminary). Neo4j is not used.")
        return retriever
    probe = Retriever.from_config()
    probe.close()
    print("Retrieval: Neo4j.")
    return Retriever.from_config()


def _check_setup(source):
    try:
        load_api_key()
    except MissingAPIKey:
        print("GROQ_API_KEY was not found. Add it to .env as GROQ_API_KEY=your_key")
        print(".env is git-ignored. Do not commit the key.")
        sys.exit(1)
    try:
        live = set(list_model_ids())
    except Exception:
        print("API connection error")
        print("The key was found, but the Groq model list could not be loaded.")
        sys.exit(1)
    missing = [model_id for model_id in MODEL_IDS if model_id not in live]
    if missing:
        print("These models are not available on this Groq account:")
        print(", ".join(missing))
        print("Available models:")
        print(", ".join(sorted(live)))
        sys.exit(1)
    print("Groq models verified: " + ", ".join(MODEL_IDS))
    if source == "neo4j":
        try:
            probe = Retriever.from_config()
            probe.close()
        except RetrievalError as exc:
            print(exc)
            print("Neo4j must be running with the Milestone 2 graph loaded.")
            print("Until then, run with --source csv.")
            sys.exit(1)


def main(argv=None):
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Compare three Groq models on one F1 question.")
    parser.add_argument("question", nargs="*", help="Ask one question and exit. Leave empty to chat.")
    parser.add_argument("--shot", choices=["zero", "few", "both"], default="few",
                        help="zero-shot, few-shot, or both (default: few)")
    parser.add_argument("--source", choices=["csv", "neo4j"], default="csv",
                        help="where the facts come from (default: csv, while Neo4j is unavailable)")
    parser.add_argument("--method", choices=["embedding", "rules"], default="rules",
                        help="intent classifier (default: rules; embedding needs SciPy)")
    parser.add_argument("--version", choices=["baseline", "improved"], default="improved",
                        help="baseline prompt, or the checklist prompt from the improvement experiment")
    parser.add_argument("--show-prompt", action="store_true", help="print the Persona / Context / Task prompt")
    args = parser.parse_args(argv)

    _check_setup(args.source)
    if args.method == "embedding":
        print("Loading the intent classifier (the first run downloads a small model)...")
        try:
            get_classifier()
        except Exception as exc:
            detail = str(exc).strip().splitlines()[-1] if str(exc).strip() else exc.__class__.__name__
            print("The embedding classifier could not be loaded: " + detail)
            print("Run the same command with --method rules to use the rule-based classifier.")
            sys.exit(1)
    retriever = open_retriever(args.source)
    session = Session(method=args.method)
    styles = {"zero": "zero-shot", "few": "few-shot", "both": "zero-shot and few-shot"}
    print(f"Prompting: {styles[args.shot]}. Prompt version: {args.version}. Classifier: {args.method}.")

    question = " ".join(args.question).strip()
    if question:
        run_question(session, retriever, question, args.shot, args.show_prompt, args.version)
        retriever.close()
        return

    print("Commands: /zero  /few  /both  /cache  /quit")
    shot = args.shot
    try:
        while True:
            try:
                text = input("\nQuestion> ").strip()
            except EOFError:
                print()
                break
            if not text:
                continue
            if text in {"/quit", "/exit"}:
                break
            if text == "/zero":
                shot = "zero"
                print("Using zero-shot prompts.")
                continue
            if text == "/few":
                shot = "few"
                print("Using few-shot prompts.")
                continue
            if text == "/both":
                shot = "both"
                print("Each question will be asked zero-shot and few-shot.")
                continue
            if text == "/cache":
                print(f"Entity cache: {_slot_text(session.slots)}")
                continue
            run_question(session, retriever, text, shot, args.show_prompt, args.version)
    except KeyboardInterrupt:
        print()
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
