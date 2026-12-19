from streamlit.testing.v1 import AppTest

from src.core.profile import ProfileStore


def onboarding_app(db_path):
    import streamlit as st

    from src.core.profile import ProfileStore
    from src.web_app.components.onboarding import render_onboarding
    from src.web_app.components.profile_picker import (
        current_profile,
        onboarding_skipped,
        render_profile_picker,
    )

    store = ProfileStore(db_path)
    render_profile_picker(store)
    active = current_profile(store)
    if active is None and not onboarding_skipped():
        render_onboarding(store)
    else:
        st.write("PAGE SHOWN")


def run(path):
    return AppTest.from_function(onboarding_app, args=(str(path),), default_timeout=10).run()


def submit(at):
    at.button[0].click().run()  # the form's submit button


def test_new_user_sees_the_form_with_sensible_defaults(tmp_path):
    at = run(tmp_path / "p.db")
    assert not at.exception
    assert [r.label for r in at.radio] == [
        "How familiar are you with investing?",
        "How do you feel about your investments going up and down?",
    ]
    assert at.radio[0].value == "beginner" and at.radio[1].value == "moderate"
    assert not any("PAGE SHOWN" in m.value for m in at.markdown)


def test_valid_submit_saves_profile_and_activates_it(tmp_path):
    path = tmp_path / "p.db"
    at = run(path)
    at.text_input[0].input("Sam")
    at.radio[0].set_value("intermediate")
    at.multiselect[0].set_value(["Buy a home", "my own goal"])
    at.radio[1].set_value("conservative")
    submit(at)
    saved = ProfileStore(path).list_all()
    assert len(saved) == 1
    p = saved[0]
    assert (p.name, p.level, p.risk) == ("Sam", "intermediate", "conservative")
    assert p.goals == ["Buy a home", "my own goal"]
    assert at.session_state["profile_id"] == p.id
    assert any("PAGE SHOWN" in m.value for m in at.markdown)  # form is gone, the page shows
    assert at.selectbox[0].value == p.id


def test_missing_name_shows_friendly_error_and_saves_nothing(tmp_path):
    path = tmp_path / "p.db"
    at = run(path)
    submit(at)
    assert at.error[0].value == "Please enter a name for this profile."
    assert ProfileStore(path).list_all() == []
    assert at.text_input[0].label == "What should we call you?"  # form still showing


def test_too_many_goals_is_rejected_by_the_form(tmp_path):
    at = run(tmp_path / "p.db")
    assert at.multiselect[0].max_selections == 5


def test_skip_shows_the_page_and_new_user_pick_brings_form_back(tmp_path):
    at = run(tmp_path / "p.db")
    next(b for b in at.button if b.label == "Skip for now").click().run()
    assert any("PAGE SHOWN" in m.value for m in at.markdown)
    # Re-picking "New user" changes nothing, so a button brings the questions back.
    next(b for b in at.button if b.label == "Set up my profile").click().run()
    assert at.text_input[0].label == "What should we call you?"


def test_switching_profiles_back_to_new_user_shows_the_form_again(tmp_path):
    path = tmp_path / "p.db"
    ProfileStore(path).create("Ana", "beginner", [], "moderate")
    at = run(path)
    at.selectbox[0].select(ProfileStore(path).list_all()[0].id).run()
    assert any("PAGE SHOWN" in m.value for m in at.markdown)
    at.selectbox[0].select("").run()
    assert at.text_input[0].label == "What should we call you?"
