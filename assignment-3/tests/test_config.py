from ownvlm.config import load_config, merge, parse_value


def test_override_values_are_typed():
    assert parse_value("3e-4") == 3e-4 and isinstance(parse_value("3e-4"), float)
    assert parse_value("1.0e-3") == 1e-3
    assert parse_value("64") == 64 and isinstance(parse_value("64"), int)
    assert parse_value("lora") == "lora"
    assert parse_value("{type: resampler, queries: 64}") == {"type": "resampler", "queries": 64}
    assert parse_value("[find, describe]") == ["find", "describe"]
    prompt = "Please provide the box of the region this sentence describes: {phrase}."
    assert parse_value(prompt) == prompt


def test_overrides_reach_nested_keys():
    cfg = load_config(overrides=["train.lr_connector=3e-4", "model.connector={type: shuffle_mlp, k: 2}", "name=x"])
    assert cfg["train"]["lr_connector"] == 3e-4 and cfg["model"]["connector"] == {"type": "shuffle_mlp", "k": 2}
    assert cfg["name"] == "x" and cfg["train"]["batch_size"] == 64


def test_merge_keeps_unrelated_defaults():
    merged = merge({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}, "d": 3}
