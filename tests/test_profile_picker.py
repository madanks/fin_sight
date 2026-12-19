from streamlit.testing.v1 import AppTest

from src.core.profile import ProfileStore


def picker_app(db_path, preselect=None):
    """Script run by AppTest: draws the picker and records what it returned."""
    import streamlit as st

    from src.core.profile import ProfileStore
    from src.web_app.components.profile_picker import (
        PROFILE_KEY,
        current_profile,
        render_profile_picker,
    )

    store = ProfileStore(db_path)
    if preselect and PROFILE_KEY not in st.session_state:
        st.session_state[PROFILE_KEY] = preselect
    shown = render_profile_picker(store)
    st.session_state["shown"] = shown.id if shown else None
    st.session_state["current"] = current_profile(store).id if current_profile(store) else None


def run(db_path, preselect=None):
    return AppTest.from_function(picker_app, args=(str(db_path), preselect)).run()


def add(path, name="Sam", level="beginner", risk="conservative"):
    return ProfileStore(path).create(name, level, ["Save"], risk)


def test_no_profiles_means_new_user(tmp_path):
    at = run(tmp_path / "p.db")
    assert not at.exception
    box = at.selectbox[0]
    assert box.options == ["New user"] and box.value == ""  # shows "New user", not a blank
    assert at.session_state["shown"] is None
    assert "Answer a few questions" in at.caption[0].value


def test_lists_profiles_after_new_user(tmp_path):
    a = add(tmp_path / "p.db", "Sam", "beginner")
    add(tmp_path / "p.db", "Ana", "intermediate")
    box = run(tmp_path / "p.db").selectbox[0]
    assert box.options == ["New user", "Sam · beginner", "Ana · intermediate"]
    assert box.value == ""  # starts as a new user until one is chosen
    assert a.id  # profiles exist


def test_choosing_a_profile_makes_it_current(tmp_path):
    p = add(tmp_path / "p.db", "Sam", "beginner", "growth")
    at = run(tmp_path / "p.db")
    at.selectbox[0].select(p.id).run()
    assert at.session_state["shown"] == p.id == at.session_state["current"]
    assert "Beginner · growth risk" in at.caption[0].value


def test_switching_back_to_new_user(tmp_path):
    p = add(tmp_path / "p.db")
    at = run(tmp_path / "p.db", preselect=p.id)
    assert at.session_state["shown"] == p.id
    at.selectbox[0].select("").run()
    assert at.session_state["shown"] is None and at.session_state["current"] is None


def test_stale_selection_falls_back_to_new_user(tmp_path):
    at = run(tmp_path / "p.db", preselect="deleted-profile-id")
    assert not at.exception
    assert at.session_state["shown"] is None
