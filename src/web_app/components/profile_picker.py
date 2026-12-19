"""Sidebar profile picker.

There is no login. The chosen profile id lives in Streamlit's session state
(one per browser session), and the profiles themselves are saved by
``ProfileStore``. Choosing "New user" means no profile yet, which is the cue
for the onboarding questions (step 2.3).
"""

from __future__ import annotations

import streamlit as st

from src.core.profile import Profile, ProfileStore
from src.utils.logging import get_logger
from src.web_app.components.layout import html

log = get_logger(__name__)

PROFILE_KEY = "profile_id"  # session-state key holding the chosen profile id
NEW_USER_ID = ""  # stored while no profile is chosen (a real option, so the box shows it)
NEW_USER_LABEL = "New user"
PENDING_KEY = "profile_id_pending"  # a choice to apply at the next picker draw
SKIP_KEY = "onboarding_skipped"  # True once a new user chose "Skip for now"


@st.cache_resource
def get_profile_store() -> ProfileStore:
    """One shared store for the app (opens .data/profiles.db on first use)."""
    return ProfileStore()


def select_profile(profile_id: str | None) -> None:
    """Make a profile the active one (None = new user).

    The picker widget may already be drawn in this run, and Streamlit does not
    allow changing a drawn widget's value, so the choice is applied the next
    time the picker is drawn. Call ``st.rerun()`` after this if needed.
    """
    st.session_state[PENDING_KEY] = profile_id or NEW_USER_ID


def skip_onboarding() -> None:
    """Let a new user use the app without a profile (until they pick one)."""
    log.info("onboarding skipped")
    st.session_state[SKIP_KEY] = True


def onboarding_skipped() -> bool:
    return bool(st.session_state.get(SKIP_KEY))


def _on_pick() -> None:
    # Choosing anything in the picker is a fresh start: "New user" shows the questions again.
    st.session_state[SKIP_KEY] = False


def current_profile(store: ProfileStore) -> Profile | None:
    """The active profile, or None for a new user or a profile that was deleted."""
    profile_id = st.session_state.get(PROFILE_KEY)
    return store.get(profile_id) if profile_id else None


def _describe(profile: Profile) -> str:
    return f"{profile.name} · {profile.level}"


def render_profile_picker(store: ProfileStore) -> Profile | None:
    """Draw the picker in the current container and return the active profile."""
    profiles = {p.id: p for p in store.list_all()}

    if PENDING_KEY in st.session_state:  # a choice made after the picker was last drawn
        st.session_state[PROFILE_KEY] = st.session_state.pop(PENDING_KEY)
        log.info("profile selected id=%s", st.session_state[PROFILE_KEY] or "new_user")

    # A saved choice can point at a profile that no longer exists; fall back to new user.
    if st.session_state.get(PROFILE_KEY) not in profiles:
        if st.session_state.get(PROFILE_KEY):
            log.warning("saved profile choice no longer exists; using new user")
        st.session_state[PROFILE_KEY] = NEW_USER_ID

    html('<div class="fs-side-label">PROFILE</div>')
    st.selectbox(
        "Profile",
        options=[NEW_USER_ID, *profiles],
        key=PROFILE_KEY,
        format_func=lambda pid: NEW_USER_LABEL if pid == NEW_USER_ID else _describe(profiles[pid]),
        label_visibility="collapsed",
        on_change=_on_pick,
    )

    profile = profiles.get(st.session_state[PROFILE_KEY])  # None for a new user
    if profile:
        st.caption(f"{profile.level.title()} · {profile.risk} risk")
    elif onboarding_skipped():
        st.button("Set up my profile", key="setup_profile", on_click=_on_pick, width="stretch")
    else:
        st.caption("Answer a few questions so FinSight can tailor its answers to you.")
    return profile
