from graph_rag.ingest import chunk_document, extract_entities, extract_relations
from graph_rag.text import strip_markup


def texts(doc_id: str, text: str, **options) -> list[str]:
    return [c.text for c in chunk_document(doc_id, text, **options)]


def test_short_paragraphs_share_a_passage_but_sections_do_not():
    chunks = chunk_document("a.md", "# One\n\nFirst.\n\nSecond.\n\n## Two\n\nThird.\n")
    assert [(c.section, c.text, c.line) for c in chunks] == [("One", "First.\n\nSecond.", 3), ("Two", "Third.", 9)]
    assert {c.title for c in chunks} == {"One"}


def test_long_text_is_cut_at_sentence_ends():
    pieces = texts("a.md", "Every word here counts. " * 100, max_chars=300)
    assert len(pieces) > 1
    assert all(len(p) <= 300 and p.endswith(".") for p in pieces)


def test_code_keeps_its_lines_and_is_not_read_as_a_heading():
    [chunk] = chunk_document("a.md", "Run this:\n\n```sh\n# Not A Heading\nmake\n```\n")
    assert chunk.section == ""
    assert chunk.text == "Run this:\n\n```\n# Not A Heading\nmake\n```"


def test_list_stays_with_its_introduction():
    [text] = texts("a.md", "You need:\n\n" + "- a thing worth listing\n" * 7, max_chars=200)
    assert text.startswith("You need:") and text.count("- ") == 7


def test_rst_headings_code_and_directives():
    source = (
        "Uploads\n=======\n\n.. currentmodule:: flask\n\nSave it like this::\n\n    if ok:\n        save()\n\n"
        ".. note::\n\n    Names are sanitized.\n\n.. code-block:: python\n    :caption: x.py\n\n    x = 1\n"
    )
    [chunk] = chunk_document("a.rst", source)
    assert chunk.section == "Uploads"
    assert "Save it like this:\n\n```\nif ok:\n    save()\n```" in chunk.text
    assert "Names are sanitized." in chunk.text
    assert "```\nx = 1\n```" in chunk.text
    assert "currentmodule" not in chunk.text and "caption" not in chunk.text


def test_front_matter_is_skipped():
    assert texts("a.md", "---\ntitle: x\n---\n\nBody.\n") == ["Body."]


def test_strip_markup():
    assert strip_markup("**Bold** `code` and [a link](http://x)") == "Bold code and a link"
    assert strip_markup("[![CI](badge.svg)](http://x) Title") == "Title"
    assert strip_markup("Use :class:`~flask.Flask` and `Jinja <http://x>`_ with *care*.") == (
        "Use flask.Flask and Jinja with care."
    )
    assert strip_markup("a * b * c and snake_case_name") == "a * b * c and snake_case_name"


def test_sentence_openers_are_not_names():
    assert extract_entities("Instead, call Werkzeug. Check the logs. Flask uses Werkzeug.") == ["Werkzeug", "Flask"]


def test_relations_stop_at_the_name():
    assert extract_relations("The AuroraRouter uses TokenVault for request signing.") == [
        ("AuroraRouter", "uses", "TokenVault")
    ]
    assert extract_relations("Gunicorn is a WSGI server.") == []


def test_django_style_rst_in_txt_files():
    text = (
        "======\nModels\n======\n\n.. _fields:\n\nSee :doc:`the guide </topics/db>` and :setting:`DEBUG`.\n\n"
        ".. versionadded:: 5.2\n\n.. class:: CharField(max_length)\n\n    Holds a short string.\n"
    )
    chunks = chunk_document("ref/models.txt", text)
    everything = "\n".join(c.text for c in chunks)
    assert chunks[0].title == "Models"
    assert "See the guide and DEBUG." in everything
    assert "New in version 5.2" in everything
    assert "CharField(max_length)" in everything and "Holds a short string." in everything
    assert ".." not in everything


def test_front_matter_title_notes_and_shortcodes():
    text = (
        '---\ntitle: "Taints and Tolerations"\nweight: 40\n---\n\n<!-- overview -->\n\n'
        'A {{< glossary_tooltip text="node" term_id="node" >}} can repel pods.\n\n'
        ':::note Careful\n\nThis part matters.\n\n:::\n'
    )
    [chunk] = chunk_document("taints.md", text)
    assert chunk.title == "Taints and Tolerations"
    assert chunk.text == "A node can repel pods.\n\nCareful\n\nThis part matters."


def test_myst_directives_and_roles():
    text = (
        "# Testing\n\nThe {class}`CliRunner` runs commands.\n\n```{note} Careful\nIt is not thread safe.\n```\n\n"
        "```{code-block} python\n:caption: cat.py\n\nimport click\n```\n\n```{toctree}\nother\n```\n"
    )
    [chunk] = chunk_document("testing.md", text)
    assert chunk.text == (
        "The CliRunner runs commands.\n\nCareful\n\nIt is not thread safe.\n\n```\nimport click\n```"
    )
