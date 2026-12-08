
from router import detect_complexity, build_prompt


def test_simple_request():
    complex_task, flags = detect_complexity(
        "What is Python?"
    )

    assert complex_task is False
    assert flags == []


def test_complex_request():
    complex_task, flags = detect_complexity(
        "Compare and analyse two AI architectures"
    )

    assert complex_task is True
    assert len(flags) > 0


def test_classification_prompt():
    prompt = build_prompt(
        "Classification",
        "I love this product"
    )

    assert "classify" in prompt.lower()
    assert "confidence" in prompt.lower()


def test_extraction_prompt():
    prompt = build_prompt(
        "Extraction",
        "My name is Rahul"
    )

    assert "extract" in prompt.lower()
    assert "confidence" in prompt.lower()


def test_summarisation_prompt():
    prompt = build_prompt(
        "Summarisation",
        "AI is changing the world."
    )

    assert "summary" in prompt.lower()


def test_qa_prompt():
    prompt = build_prompt(
        "Q&A",
        "What is machine learning?"
    )

    assert "answer" in prompt.lower()
