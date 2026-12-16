"""Shared layout helpers: asset paths, stylesheet loading, page headings."""

import base64
from functools import cache
from pathlib import Path

import streamlit as st

WEB_APP_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = WEB_APP_DIR / "assets"

# The logo is split in two layers so its lettering can follow the theme:
#   logo_color.png - robot, blue "Sight", green bars (same in every theme)
#   logo_ink.png   - mask of the "Fin" wordmark and tagline; CSS fills it with
#                    the current text color (dark on light, light on dark)
# finsight_logo.png is the original single-image master these were made from.
LOGO_COLOR_PATH = ASSETS_DIR / "logo_color.png"
LOGO_INK_PATH = ASSETS_DIR / "logo_ink.png"
FAV_PATH = ASSETS_DIR / "finsight_fav.png"
CSS_FILE = ASSETS_DIR / "styles.css"


def html(content: str) -> None:
    """Render a snippet of trusted HTML."""
    st.markdown(content, unsafe_allow_html=True)


def load_styles() -> None:
    """Inject the FinSight stylesheet into the page."""
    if not CSS_FILE.exists():
        st.error(
            f"FinSight stylesheet was not found: {CSS_FILE}. "
            "Confirm that styles.css is inside src/web_app/assets/."
        )
        return
    css = CSS_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_heading(eyebrow: str, title: str, subtitle: str) -> None:
    """Small uppercase label, the page title, and a one-line description."""
    html(f'<div class="fs-page-topline">{eyebrow}</div>')
    st.title(title)
    html(f'<div class="fs-page-subtitle">{subtitle}</div>')


def _data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@cache
def logo_html() -> str | None:
    """Theme-aware logo markup, or None if the logo files are missing."""
    if not (LOGO_COLOR_PATH.exists() and LOGO_INK_PATH.exists()):
        return None
    color, ink = _data_uri(LOGO_COLOR_PATH), _data_uri(LOGO_INK_PATH)
    # One line, no indentation: Markdown would treat indented lines as code.
    return (
        '<div class="fs-logo" role="img" aria-label="FinSight, See Finance Clearly.">'
        f'<img src="{color}" alt="">'
        f'<div class="fs-logo-ink" style="--fs-ink-mask:url({ink})"></div>'
        "</div>"
    )
