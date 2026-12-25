# User profiles

[← Back to the README](../README.md)

## User profiles (no login)

There are no accounts. A **sidebar picker** chooses who is using the app: "New
user" or a saved profile. A new user sees a short **onboarding form** (name,
level, goals, risk comfort) in place of the page, or can skip it. Profiles are
saved on the user's own computer in `.data/profiles.db` (SQLite, git-ignored),
and the chosen profile lives in Streamlit's session state.

A profile changes behavior in two places you can demo:

1. **The prompt.** Every Q&A answer gets a short "About the user" block:
   level, risk tolerance and goals, plus a style rule (beginners get simple
   words and examples; intermediate users skip the basics; conservative users
   get clear downside warnings). The **name is never sent to the model**, and
   goals are labelled as information, not instructions.
2. **Retrieval.** Beginners are steered to beginner articles. If an article of
   another level is much more relevant (score at least 0.15 higher than the
   best beginner passage, up to half of the 6 results), it is moved to the
   front and marked "(more advanced)", so a beginner who asks about tax-loss
   harvesting still reaches the right article. Intermediate users get all
   levels ranked by relevance, since only 30 of the 105 articles are
   intermediate.

Two levels (beginner, intermediate) are used on purpose: they match the
article metadata, and there is no content written for experts.
