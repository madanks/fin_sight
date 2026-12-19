import pytest

from src.core.config import get_settings
from src.core.profile import (
    LEVEL_CHOICES,
    MAX_GOALS,
    MAX_NAME_CHARS,
    RISK_LEVELS,
    ProfileError,
    ProfileStore,
)
from src.rag.knowledge import LEVELS


@pytest.fixture
def store(tmp_path):
    return ProfileStore(tmp_path / "profiles.db")


def make(store, **over):
    args = {"name": "Sam", "level": "beginner", "goals": ["Buy a house"], "risk": "conservative"}
    return store.create(**{**args, **over})


def test_levels_match_the_knowledge_base():
    assert set(LEVEL_CHOICES) == LEVELS


def test_create_and_get_round_trip(store):
    p = make(store, name="  Sam   Lee ", goals=["Buy a house", "  Retire  early "])
    assert p.name == "Sam Lee" and p.goals == ["Buy a house", "Retire early"]
    assert p.created_at == p.updated_at and len(p.id) == 32
    assert store.get(p.id) == p
    assert store.get("missing") is None


def test_list_all_is_oldest_first_and_empty_at_start(store):
    assert store.list_all() == []
    a, b = make(store, name="A"), make(store, name="B")
    assert [p.id for p in store.list_all()] == [a.id, b.id]


def test_update_changes_fields_and_keeps_the_rest(store):
    p = make(store)
    saved = store.update(p.id, level="intermediate", goals=["Save for retirement"])
    assert (saved.level, saved.goals, saved.name, saved.risk) == (
        "intermediate", ["Save for retirement"], "Sam", "conservative",
    )
    assert saved.created_at == p.created_at and saved.updated_at >= p.updated_at
    assert store.get(p.id) == saved


def test_update_rejects_unknown_fields_and_missing_profiles(store):
    p = make(store)
    with pytest.raises(ProfileError, match="Cannot change"):
        store.update(p.id, id="other")
    with pytest.raises(ProfileError, match="no longer exists"):
        store.update("missing", name="X")
    assert store.get(p.id).name == "Sam"  # a rejected update changes nothing


def test_delete(store):
    p = make(store)
    assert store.delete(p.id) is True
    assert store.get(p.id) is None and store.delete(p.id) is False


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "   "},
        {"name": "x" * (MAX_NAME_CHARS + 1)},
        {"name": None},
        {"level": "expert"},
        {"risk": "yolo"},
        {"goals": "retire"},
        {"goals": [1]},
        {"goals": [f"g{i}" for i in range(MAX_GOALS + 1)]},
        {"goals": ["x" * 101]},
    ],
)
def test_invalid_input_is_rejected_and_nothing_saved(store, bad):
    with pytest.raises(ProfileError):
        make(store, **bad)
    assert store.list_all() == []


def test_blank_and_duplicate_goals_are_dropped(store):
    assert make(store, goals=["", "  ", "Travel", "Travel"]).goals == ["Travel"]


def test_all_allowed_values_are_accepted(store):
    for level in LEVEL_CHOICES:
        for risk in RISK_LEVELS:
            make(store, level=level, risk=risk)
    assert len(store.list_all()) == len(LEVEL_CHOICES) * len(RISK_LEVELS)


def test_data_survives_reopening_the_file(tmp_path):
    path = tmp_path / "nested" / "profiles.db"  # parent folder is created
    p = make(ProfileStore(path))
    assert ProfileStore(path).get(p.id) == p


def test_memory_store_works_for_tests():
    mem = ProfileStore(":memory:")
    p = make(mem)
    assert mem.list_all() == [p]


def test_prompt_line_describes_the_user(store):
    line = make(store, goals=["Buy a house", "Travel"], risk="growth").prompt_line()
    assert line == (
        "User profile: beginner investor, growth risk tolerance, goals: Buy a house; Travel."
    )
    assert "not stated" in make(store, goals=[]).prompt_line()


def test_default_location_comes_from_settings():
    s = get_settings()
    assert s.storage.data_dir.name == ".data"
