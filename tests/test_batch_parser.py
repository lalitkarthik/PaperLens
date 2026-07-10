from paperlens.app.rag.store import _parse_bool_array as p


def test_clean_json():
    assert p('{"answers": [true, false, true]}', 3) == [True, False, True]


def test_json_with_surrounding_prose():
    assert p('here you go: {"answers":[false,false]} done', 2) == [False, False]


def test_code_fenced_json():
    assert p('```json\n{"answers": [true]}\n```', 1) == [True]


def test_fallback_token_scan():
    assert p('1. YES 2. NO 3. YES', 3) == [True, False, True]


def test_conservative_default_on_garbage():
    assert p('garbage', 2) == [False, False]


def test_pads_short_arrays():
    assert p('{"answers": [true]}', 3) == [True, False, False]
