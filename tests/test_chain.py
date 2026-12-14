from lit.chain import _strip_text_tags


def test_strip_wrapping_tags():
    assert _strip_text_tags("<text>hello world</text>") == "hello world"


def test_strip_no_tags():
    assert _strip_text_tags("no tags here") == "no tags here"


def test_strip_open_tag_only():
    assert _strip_text_tags("<text>content") == "content"


def test_strip_close_tag_only():
    assert _strip_text_tags("content</text>") == "content"


def test_strip_multiple_pairs():
    result = _strip_text_tags("<text>hello</text> and <text>world</text>")
    assert "<text>" not in result
    assert "</text>" not in result
    assert "hello" in result
    assert "world" in result


def test_strip_preserves_inner_content():
    inner = "The quick brown fox jumps over the lazy dog."
    assert _strip_text_tags(f"<text>{inner}</text>") == inner


def test_strip_empty_string():
    assert _strip_text_tags("") == ""
