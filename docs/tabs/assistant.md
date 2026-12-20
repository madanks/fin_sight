# AI Assistant tab

[← Back to the README](../../README.md)

## AI Assistant tab

One chat for every question (`src/web_app/pages/assistant.py`, with the drawing
helpers in `src/web_app/components/chat.py`). It calls
`Orchestrator.answer(question, history, profile)` and shows what comes back:

- **Starter questions** while the chat is empty (including one that needs two
  specialists); they disappear after the first question.
- **Who answered:** "Answered by Finance Q&A + Market" above the text.
- **Sources:** an expandable list of the cited passages (title, section, link to
  the origin article). Only passages the answer cites are listed.
- **Data labels:** each price shows its source and time, once even when two
  lookups share them. A part with no data shows a warning.
- **Disclaimer** inside the answer text, **a reference line**
  (`session · call`) under every answer, and the sidebar "Support info" shows
  the last answer's call id.
- **Fixed replies** (declined, clarify, out of scope) look like normal replies
  without sources; an error shows the friendly message with the copyable
  reference.
- **Conversation:** the last 6 messages are sent as history, so "and Apple?" works.
  "Clear conversation" starts over. The profile's level shapes answers; the
  profile name is never shown in the chat or sent to a model.
- **Dollar signs are escaped**, because Streamlit would otherwise read
  "$359 ... $400" as a maths formula.
- If the assistant cannot start (a missing key, say), the tab shows a friendly
  message and the support reference instead of a stack trace.
