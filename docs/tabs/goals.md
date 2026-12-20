# Financial Goals tab

[← Back to the README](../../README.md)

## Financial Goals tab

Saved goals and a what-if calculator (`src/web_app/pages/goals.py`). It calls
`GoalService` and the same Python maths the Goals specialist uses, with no model, so
the numbers match what the assistant says.

- **One card per saved goal:** the target, date, amount saved, monthly saving and the
  assumed yearly return; the projected amount (base case), how much is still needed
  and the monthly amount needed; a plain line saying whether the base case reaches the
  goal or by how much it falls short; the low-to-high range; and a projection chart
  (low, base and high lines with the target as a dashed line). Figures are whole
  dollars, because they are illustrations.
- **Add or update a goal:** a form (name, target, years, saved so far, monthly saving,
  optionally your own assumed return; the default follows your risk answer). **Edit**
  fills the form from a saved goal; saving under an existing name updates it.
  **Remove** is a button on the card. Each only **prepares** a change and shows the
  Approve / Reject card at the top of the page (the same rule and pending proposals as
  in the chat); a decided card shrinks to one line.
- **Calculator:** a what-if that is never saved. With no monthly amount it shows how
  much you would need to save each month (low, base, high); with one it shows what
  that grows to in each case and what the same saving is worth with no growth. It works
  without a profile (using the moderate default return); saving goals needs one.
- A goal whose date has passed is flagged. The goals disclaimer is at the bottom.

## Goals specialist

`GoalsAgent` (`src/agents/goals_agent.py`) explains what it takes to reach a
savings target and can propose saving a goal. As with the Portfolio agent, the
model never does arithmetic and never saves anything.

- **The maths is Python** (`src/core/goal_math.py`): what a plan grows to (monthly
  compounding), the monthly amount needed, and how many months a plan takes. Every
  result has a **low, base and high case** (the assumed yearly return plus and minus
  2 points) because a single number would look like a forecast. The base return
  comes from the profile's risk answer (conservative 4%, moderate 6%, growth 8%)
  unless the user gives one, and the rate used is always shown with the answer as
  an assumption.
- **Five tools:** `calculate_goal` (monthly needed or projected value for a target and
  years), `calculate_time_to_goal` (how long a plan takes), `get_goals` (saved goals
  with projections), `propose_save_goal` and `propose_remove_goal`. The calculators
  work without a profile; reading or saving goals needs one. There is no approve tool.
- **Saved goals** (`src/core/goals.py`, `.data/goals.db`) are per profile, up to 10, and
  change only through `GoalStore.apply_approved`, which accepts only an approved
  proposal of kind `goals` and refuses a goal that changed after the suggestion.
- **One approval step for both kinds of card.** Portfolio and goal proposals share one
  registry; each proposal has a `kind`. The `ApprovalDesk` (`src/tools/approval_desk.py`)
  sends the Approve and Reject buttons to the service that owns the kind, and a
  portfolio store can never apply a goal (or the reverse): the wrong kind is refused
  without using up the proposal.
- **Code checks the answer:** a dollar figure with no successful tool call is replaced;
  "I've saved your goal" is replaced with what is true; no tool call and not a short
  clarifying question gets a fixed decline (with a hint to choose a profile when none
  is chosen); the "Nothing has been saved yet" sentence is added by code.
- The [Financial Goals tab](#financial-goals-tab) shows the same projections without a model.
