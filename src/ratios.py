# python -m src.ratios

def safe_divide(numerator, denominator):
    if numerator is None or denominator is None:
        return None

    if denominator == 0:
        return None

    return numerator / denominator


def get_value(data, key):
    return data.get(key)


def calculate_ratios(data):

    statements = data["financial_statements"]

    bs = statements["balance_sheet"]
    income = statements["income_statement"]
    cash_flow = statements["cash_flow_statement"]

    ratios = {
        "liquidity": [],
        "profitability": [],
        "solvency": [],
        "efficiency": [],
        "market": []
    }

    def add_ratio(category, name, formula, numerator,
                  denominator, unit="times", multiplier=1):

        result = safe_divide(numerator, denominator)

        if result is None:
            return

        result *= multiplier

        ratios[category].append({
            "ratio_name": name,
            "formula": formula,
            "calculation": (
                f"{numerator} / {denominator}"
                + (f" * {multiplier}" if multiplier != 1 else "")
            ),
            "result": round(result, 4),
            "unit": unit
        })

    # =================================
    # 1. LIQUIDITY
    # =================================

    current_assets = get_value(bs, "current_assets")
    current_liabilities = get_value(bs, "current_liabilities")
    inventory = get_value(bs, "inventory")
    cash = get_value(bs, "cash_and_equivalents")

    add_ratio(
        "liquidity",
        "Current Ratio",
        "Current Assets / Current Liabilities",
        current_assets, current_liabilities
    )

    if current_assets is not None and inventory is not None:
        add_ratio(
            "liquidity",
            "Quick Ratio",
            "(Current Assets - Inventory) / Current Liabilities",
            current_assets - inventory,
            current_liabilities
        )

    add_ratio(
        "liquidity",
        "Cash Ratio",
        "Cash / Current Liabilities",
        cash, current_liabilities
    )

    # =================================
    # 2. PROFITABILITY
    # =================================

    revenue = get_value(income, "revenue")
    gross_profit = get_value(income, "gross_profit")
    operating_income = get_value(income, "operating_income")
    net_income = get_value(income, "net_income")

    add_ratio(
        "profitability",
        "Gross Profit Margin",
        "(Gross Profit / Revenue) * 100",
        gross_profit, revenue, "%", 100
    )

    add_ratio(
        "profitability",
        "Operating Profit Margin",
        "(Operating Income / Revenue) * 100",
        operating_income, revenue, "%", 100
    )

    add_ratio(
        "profitability",
        "Net Profit Margin",
        "(Net Income / Revenue) * 100",
        net_income, revenue, "%", 100
    )

    # Average values are preferable.
    # If unavailable, use ending values and flag the proxy.

    total_assets = get_value(bs, "total_assets")
    equity = get_value(bs, "shareholders_equity")

    average_assets = bs.get("average_total_assets", total_assets)
    average_equity = bs.get("average_shareholders_equity", equity)

    add_ratio(
        "profitability",
        "Return on Assets",
        "(Net Income / Average Total Assets) * 100",
        net_income, average_assets, "%", 100
    )

    add_ratio(
        "profitability",
        "Return on Equity",
        "(Net Income / Average Shareholders Equity) * 100",
        net_income, average_equity, "%", 100
    )

    # =================================
    # 3. SOLVENCY
    # =================================

    liabilities = get_value(bs, "total_liabilities")
    interest = get_value(income, "interest_expense")

    add_ratio(
        "solvency",
        "Debt-to-Equity Ratio",
        "Total Liabilities / Shareholders Equity",
        liabilities, equity
    )

    add_ratio(
        "solvency",
        "Debt Ratio",
        "(Total Liabilities / Total Assets) * 100",
        liabilities, total_assets, "%", 100
    )

    add_ratio(
        "solvency",
        "Interest Coverage Ratio",
        "Operating Income / Interest Expense",
        operating_income, interest
    )

    # =================================
    # 4. EFFICIENCY
    # =================================

    average_inventory = bs.get("average_inventory", inventory)
    receivables = get_value(bs, "accounts_receivable")
    average_receivables = bs.get(
        "average_accounts_receivable", receivables
    )

    cost_of_goods_sold = get_value(income, "cost_of_goods_sold")

    add_ratio(
        "efficiency",
        "Total Asset Turnover",
        "Revenue / Average Total Assets",
        revenue, average_assets
    )

    add_ratio(
        "efficiency",
        "Inventory Turnover",
        "Cost of Goods Sold / Average Inventory",
        cost_of_goods_sold, average_inventory
    )

    add_ratio(
        "efficiency",
        "Receivables Turnover",
        "Net Credit Sales / Average Accounts Receivable",
        income.get("net_credit_sales", revenue),
        average_receivables
    )

    # =================================
    # 5. CASH FLOW
    # =================================

    operating_cash_flow = cash_flow.get("operating_cash_flow")

    add_ratio(
        "solvency",
        "Operating Cash Flow Ratio",
        "Operating Cash Flow / Current Liabilities",
        operating_cash_flow, current_liabilities
    )

    return ratios