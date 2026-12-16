"""Page registry.

Each module in this package describes one sidebar menu entry and exposes:
    TITLE   - the label shown in the sidebar
    ICON    - a Material icon, e.g. ":material/chat:"
    render  - a function that draws the page

To add a page: create a module with those three names, import it here,
and add it to PAGES. The order below is the order of the sidebar menu.
"""

from types import ModuleType

from . import assistant, goals, markets, portfolio

PAGES: list[ModuleType] = [assistant, portfolio, markets, goals]
