# Portfolio tab

[← Back to the README](../../README.md)

## Portfolio tab

The dashboard for the active profile's saved holdings
(`src/web_app/pages/portfolio.py`). It calls the portfolio service directly, with
no model, so the numbers are the same ones the Portfolio specialist explains.

- **Four headline numbers:** total value, total gain (in dollars and percent,
  compared with what was paid), number of holdings and the largest holding.
- **Two charts:** allocation by type (stocks, bonds, cash, other) and each
  holding's share of the value.
- **Worth noticing:** the plain observations from the analysis (a holding above
  25% of the value, fewer than 5 holdings, no bonds, a holding with no price),
  labelled as facts about the numbers and not recommendations.
- **Holdings table:** shares, average cost, price, value, gain and weight, then
  one line saying where the prices came from and how fresh they are.
- **Changing the portfolio:** "Add, change or remove holdings" (a form) and a CSV
  upload. Each only **prepares** a change and shows the approval card at the top
  of the page; nothing is saved until **Approve** is pressed (the same rule and the
  same pending proposals as in the chat). A decided card shrinks to one line.
- A holding whose price cannot be found is flagged and left out of the totals.
  Prices come from the cache or the free source only: opening the tab never spends
  the Alpha Vantage budget.
- With no profile the tab asks you to choose one; an empty portfolio offers to
  load the 7-holding sample (as a card to approve).

## Portfolio specialist and the approval step

The Portfolio specialist explains the holdings a person has saved (value, gain,
allocation, concentration) and prepares changes to them. It never saves a change
itself. The rule that matters, in the order it is enforced:

1. **The model can only propose.** `src/tools/portfolio_tools.py` gives it five
   tools: `get_portfolio`, `propose_add_holding`, `propose_change_holding`,
   `propose_remove_holding` and `propose_load_sample_portfolio`. There is no
   approve tool and no write tool. A proposal tool returns "waiting for the
   user" and never returns the proposal's id.
2. **Only the Approve button saves.** `ProposalRegistry` (`src/core/approval.py`)
   holds each pending proposal on the server, for one profile, for 30 minutes
   (at most 5 per profile). The button carries only the proposal id; the server
   saves exactly what it holds for that id. The proposal is removed first, so it
   works once. A different profile, an unknown id or an expired id is refused.
3. **The store refuses anything else.** `PortfolioStore.apply_approved`
   (`src/core/portfolio.py`) raises `TypeError` for anything that is not an
   `ApprovedProposal`, a type only the registry can build. It also checks that the
   saved holdings still match what the proposal assumed (if the portfolio changed
   after the suggestion, the change is refused) and writes all changes in one
   transaction or none.
4. **Code corrects the answer.** If the model says it "added" or "saved"
   something, the text is replaced (the agent can only propose); code adds the
   "Nothing has been saved yet" sentence whenever a proposal exists; a figure
   stated without tool data is replaced.

Numbers come from Python (`src/tools/portfolio_analysis.py`), not the model:
total value, cost, gain, weights, allocation by asset class, and plain
observations (a holding above 25% of the value, fewer than 5 holdings, no bonds,
no price available). Prices use cached or free data only; the portfolio never
spends the Alpha Vantage budget. Each profile has its own portfolio, up to 50
holdings. A CSV (symbol, shares, avg_cost) can be uploaded on the Assistant tab:
it is checked as a whole (one bad row rejects the file and names the row) and
becomes an approval card like any other change.

Why this design: a prompt-injection or a confused model can at worst create a
card that the person then sees and can reject. The Approve button is the only
path to the database, and the person decides on a plain-language list of what
will change.
