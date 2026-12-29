from app.services import rag

TEXT = """Test Person
Experience
Acme Pune, India
Engineer 2024
– Built the first thing, which
continued on a second line.
Globex Delhi, India
Intern 2023
– Built another thing.
Technical Skills
Languages: Python"""


def test_chunks_keep_their_section_and_job():
    assert rag.chunk(TEXT) == [
        "Profile\nTest Person",
        (
            "Experience\nAcme Pune, India\nEngineer 2024\n"
            "Built the first thing, which continued on a second line."
        ),
        "Experience\nGlobex Delhi, India\nIntern 2023\nBuilt another thing.",
        "Technical Skills\nLanguages: Python",
    ]


def test_search_returns_the_closest_chunk_first(monkeypatch):
    def embed(texts):
        return [[1.0, 0.0] if "Python" in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(rag, "embed", embed)

    assert rag.Index(["Go", "Python"]).search("Python?", top_k=1) == ["Python"]


def test_job_without_bullets_after_one_with_bullets_is_kept():
    text = "Experience\nAcme\n– Built it.\nGlobex\nIntern"

    assert rag.chunk(text)[-1] == "Experience\nGlobex\nIntern"


def test_long_text_is_split_with_overlap():
    pieces = rag.chunk("x" * 3000)

    assert len(pieces) == 3
    assert all(len(piece) <= rag.MAX_CHARS for piece in pieces)
