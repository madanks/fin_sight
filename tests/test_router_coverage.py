"""The router's descriptions must match where the knowledge-base articles are filed.

Tax Education searches only the ``taxes`` category and Finance Q&A cannot. A definition
question about a tax-category topic ("What is a 529 plan?") must therefore reach Tax
Education; if the router's description of it does not name the topic, the question goes to
Finance Q&A and the user is told "no information" although an article exists.
"""


from src.core.config import PROJECT_ROOT
from src.workflow.router import AGENT_DESCRIPTIONS

KB = PROJECT_ROOT / "src" / "data" / "knowledge_base"

# One phrase the Tax Education description must contain for each article filed under taxes.
# A new tax article fails the first test until it is added here and to the description.
TOPIC_IN_DESCRIPTION = {
    "529-plans.md": "529",
    "capital-gains-and-losses.md": "capital gains",
    "child-tax-credit.md": "child tax credit",
    "cost-basis.md": "cost basis",
    "deductions-and-credits.md": "deductions vs credits",
    "earned-income-tax-credit.md": "earned income tax credit",
    "estimated-tax-payments.md": "estimated tax",
    "form-w4-and-paycheck-withholding.md": "paycheck withholding",
    "health-savings-accounts.md": "hsa",
    "how-dividends-are-taxed.md": "dividends are taxed",
    "social-security-and-medicare-payroll-taxes.md": "payroll taxes",
    "standard-deduction-vs-itemizing.md": "standard deduction",
    "tax-brackets-and-marginal-rates.md": "tax brackets",
    "tax-on-interest-income.md": "tax on interest",
    "tax-loss-harvesting.md": "tax-loss harvesting",
    "wash-sale-rule.md": "wash sale",
}


def tax_articles() -> set[str]:
    return {
        p.name for p in KB.glob("*.md")
        if any(line.strip() == "category: taxes" for line in p.read_text().splitlines()[:8])
    }


def test_every_tax_article_is_listed_here():
    assert tax_articles() == set(TOPIC_IN_DESCRIPTION), (
        "A tax article was added or moved: add it to TOPIC_IN_DESCRIPTION and to the router's "
        "tax_education description."
    )


def test_the_tax_description_names_every_tax_topic():
    text = AGENT_DESCRIPTIONS["tax_education"].lower()
    missing = [t for t in TOPIC_IN_DESCRIPTION.values() if t not in text]
    assert not missing, f"tax_education description does not mention: {missing}"


def test_finance_qa_is_told_it_has_no_articles_on_the_tax_topics():
    text = AGENT_DESCRIPTIONS["finance_qa"].lower()
    assert "529" in text and "hsa" in text and "cost basis" in text and "tax_education" in text
