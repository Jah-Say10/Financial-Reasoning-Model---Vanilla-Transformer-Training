# Afrinance.AI

## Research Objective

This research aims to develop and evaluate a lightweight, domain-specialized language model with approximately 30 million parameters for automated financial statement analysis.

The proposed model will process structured financial statement data, including balance sheet, income statement and cash flow information, to perform financial ratio identification, computation and interpretation.

The research will investigate whether domain-specific training and financial reasoning-oriented fine-tuning can enable a compact language model to achieve reliable financial analysis performance while maintaining low computational requirements.

The study will evaluate the model across liquidity, profitability, solvency, efficiency and market performance indicators, focusing on numerical accuracy, financial reasoning quality, interpretation reliability, generalization and computational efficiency.

## Dataset example

X — Model input
```json
{
  "company": {
    "name": "ABC Manufacturing Ltd.",
    "industry": "Manufacturing",
    "fiscal_year": 2025,
    "currency": "USD"
  },
  "financial_statements": {
    "balance_sheet": {
      "current_assets": 500000,
      "cash_and_equivalents": 120000,
      "accounts_receivable": 150000,
      "inventory": 180000,
      "non_current_assets": 700000,
      "total_assets": 1200000,
      "current_liabilities": 250000,
      "total_liabilities": 600000,
      "long_term_debt": 350000,
      "shareholders_equity": 600000
    },
    "income_statement": {
      "revenue": 1500000,
      "cost_of_goods_sold": 900000,
      "gross_profit": 600000,
      "operating_expenses": 300000,
      "operating_income": 300000,
      "interest_expense": 50000,
      "tax_expense": 62500,
      "net_income": 187500
    },
    "cash_flow_statement": {
      "operating_cash_flow": 220000,
      "investing_cash_flow": -100000,
      "financing_cash_flow": -50000
    }
  },
  "task": {
    "instruction": "Perform a complete financial ratio analysis. Calculate the liquidity, profitability, solvency and efficiency ratios. Show the formula, numerical calculation, result and interpretation for each ratio. Provide an overall financial assessment."
  }
}
```

Y — Expected model output
```json

{
  "company": "ABC Manufacturing Ltd.",
  "fiscal_year": 2025,
  "financial_analysis": {
    "liquidity": [
      {
        "ratio_name": "Current Ratio",
        "formula": "Current Assets / Current Liabilities",
        "calculation": "500000 / 250000",
        "result": 2.0,
        "unit": "times",
        "interpretation": "The company has 2 dollars of current assets for every dollar of current liabilities. This indicates a potentially comfortable short-term liquidity position."
      },
      {
        "ratio_name": "Quick Ratio",
        "formula": "(Current Assets - Inventory) / Current Liabilities",
        "calculation": "(500000 - 180000) / 250000",
        "result": 1.28,
        "unit": "times",
        "interpretation": "The company has 1.28 dollars of liquid current assets for every dollar of current liabilities, suggesting that it can cover its short-term obligations without depending on inventory sales."
      },
      {
        "ratio_name": "Cash Ratio",
        "formula": "Cash and Equivalents / Current Liabilities",
        "calculation": "120000 / 250000",
        "result": 0.48,
        "unit": "times",
        "interpretation": "The company holds 0.48 dollars in cash for every dollar of current liabilities. It cannot cover all current liabilities using cash alone."
      }
    ],
    "profitability": [
      {
        "ratio_name": "Gross Profit Margin",
        "formula": "(Gross Profit / Revenue) * 100",
        "calculation": "(600000 / 1500000) * 100",
        "result": 40.0,
        "unit": "%",
        "interpretation": "The company retains 40% of its revenue after deducting the cost of goods sold."
      },
      {
        "ratio_name": "Operating Profit Margin",
        "formula": "(Operating Income / Revenue) * 100",
        "calculation": "(300000 / 1500000) * 100",
        "result": 20.0,
        "unit": "%",
        "interpretation": "The company generates 20% operating profit from its revenue before interest and taxes."
      },
      {
        "ratio_name": "Net Profit Margin",
        "formula": "(Net Income / Revenue) * 100",
        "calculation": "(187500 / 1500000) * 100",
        "result": 12.5,
        "unit": "%",
        "interpretation": "The company retains 12.5% of revenue as net profit after operating expenses, interest and taxes."
      },
      {
        "ratio_name": "Return on Assets",
        "formula": "(Net Income / Average Total Assets) * 100",
        "calculation": "(187500 / 1200000) * 100",
        "result": 15.625,
        "unit": "%",
        "interpretation": "The company generates approximately 15.63% net income relative to its reported total assets. This calculation uses ending assets as a proxy because opening assets are unavailable."
      },
      {
        "ratio_name": "Return on Equity",
        "formula": "(Net Income / Average Shareholders Equity) * 100",
        "calculation": "(187500 / 600000) * 100",
        "result": 31.25,
        "unit": "%",
        "interpretation": "The company generates approximately 31.25% net income relative to ending shareholders' equity. Average equity would be preferable if opening equity were available."
      }
    ],
    "solvency": [
      {
        "ratio_name": "Debt-to-Equity Ratio",
        "formula": "Total Liabilities / Shareholders Equity",
        "calculation": "600000 / 600000",
        "result": 1.0,
        "unit": "times",
        "interpretation": "The company has one dollar of total liabilities for every dollar of shareholders' equity, indicating a balance between debt financing and equity financing."
      },
      {
        "ratio_name": "Debt Ratio",
        "formula": "(Total Liabilities / Total Assets) * 100",
        "calculation": "(600000 / 1200000) * 100",
        "result": 50.0,
        "unit": "%",
        "interpretation": "Half of the company's assets are financed by liabilities."
      },
      {
        "ratio_name": "Interest Coverage Ratio",
        "formula": "Operating Income / Interest Expense",
        "calculation": "300000 / 50000",
        "result": 6.0,
        "unit": "times",
        "interpretation": "The company's operating income covers its interest expense six times, suggesting a reasonable ability to meet interest obligations."
      }
    ],
    "efficiency": [
      {
        "ratio_name": "Total Asset Turnover",
        "formula": "Revenue / Average Total Assets",
        "calculation": "1500000 / 1200000",
        "result": 1.25,
        "unit": "times",
        "interpretation": "The company generates 1.25 dollars of revenue for every dollar of reported total assets. Ending assets are used as a proxy for average assets."
      },
      {
        "ratio_name": "Inventory Turnover",
        "formula": "Cost of Goods Sold / Average Inventory",
        "calculation": "900000 / 180000",
        "result": 5.0,
        "unit": "times",
        "interpretation": "The company's inventory is turned over approximately five times during the year. Ending inventory is used as a proxy for average inventory."
      },
      {
        "ratio_name": "Receivables Turnover",
        "formula": "Revenue / Average Accounts Receivable",
        "calculation": "1500000 / 150000",
        "result": 10.0,
        "unit": "times",
        "interpretation": "The company generates ten times its reported accounts receivable in annual revenue. This is a proxy because credit sales and average receivables are unavailable."
      }
    ],
    "overall_assessment": {
      "liquidity": "The company demonstrates a potentially comfortable short-term liquidity position, with a current ratio of 2.0 and quick ratio of 1.28.",
      "profitability": "The company demonstrates positive profitability, with a net profit margin of 12.5% and operating margin of 20%.",
      "solvency": "The company has liabilities equal to 50% of its assets and a debt-to-equity ratio of 1.0.",
      "efficiency": "The company generates 1.25 dollars of revenue per dollar of ending assets and turns over its ending inventory approximately five times annually.",
      "conclusion": "ABC Manufacturing Ltd. demonstrates positive profitability, a potentially comfortable liquidity position and moderate reliance on liabilities. However, a definitive assessment requires comparison with industry benchmarks and historical financial performance."
    },
    "limitations": [
      "Average balance sheet values are unavailable.",
      "Credit sales are unavailable.",
      "Industry benchmarks are unavailable.",
      "The analysis is based on one financial year."
    ]
  }
}

```

## How to construct a scientifically useful dataset

Four complementary training task types.

| Dataset type | X | Y |
| --- | --- | --- |
| D1: Ratio calculation | Financial values | Formula + numerical result |
| D2: Ratio interpretation | Financial ratio + value | Financial explanation |
| D3: Complete analysis | Full financial statements | Complete financial analysis |
| D4: Comparative analysis | Two years of statements | Trend analysis + interpretation |

For example:

D1 — Calculation

X: Current assets = 500,000; current liabilities = 250,000.

Y: Current ratio = 2.0.

D2 — Interpretation

X: Current ratio = 2.0.

Y: The company has two units of current assets for each unit of current liabilities.

D3 — Complete analysis

X: Full balance sheet, income statement and cash flow statement.

Y: Complete financial analysis (the example above).

D4 — Comparative analysis

X: Financial statements for 2024 and 2025.

Y: Calculate ratios for both years, identify changes, and explain financial trends.

## Architecture: Afrinance-30M

The architecture should combine:

 - Decoder-only Transformer.

 - Multi-head causal self-attention.

 - Rotary Positional Embeddings (RoPE).

 - RMSNorm.

 - SwiGLU feed-forward network.

 - Tied input/output embeddings.

 - Financial-specific tokenizer.

## Proposed architecture configuration

Here is the configuration I would use as the starting point.

| Parameter | Proposed value |
| --- | --- |
| Architecture | Decoder-only Transformer |
| Parameters | Approximately 30M |
| Number of layers | 8 |
| Hidden dimension | 384 |
| Attention heads | 6 |
| Head dimension | 64 |
| Feed-forward network | SwiGLU |
| FFN intermediate dimension | 1,024 |
| Positional encoding | RoPE |
| Normalization | RMSNorm |
| Attention | Causal Multi-Head Attention |
| Vocabulary size | 32,000 |
| Maximum context length | 2,048 tokens |
| Embedding | Weight tying |
| Output | Autoregressive text generation |

This is a proposed configuration, not a claim that it is already experimentally optimal.

### Architecture diagram

### FinancialGPT-30M

Financial input

Balance sheet · Income statement · Cash flow

Financial tokenizer

Financial terminology, numerical values, JSON tokens

Token embeddings

Dimension: 384

Transformer Block 1

RMSNorm → Causal Multi-Head Attention → Residual

RMSNorm → SwiGLU → Residual

Transformer Blocks 2–9

Same architecture and dimensions

Transformer Block 10

Same architecture and dimensions

RoPE applied within attention layers

Final RMSNorm + Language Model Head

32,000 vocabulary · Tied embeddings

Financial analysis output

Ratio calculation · Financial interpretation · Performance assessment

### Exact parameter budget

| Component | Parameters |
| --- | --- |
| Token embeddings (32,000 × 384) | 12,288,000 |
| 10 attention blocks | 5,898,240 |
| 10 SwiGLU networks | 11,796,480 |
| RMSNorm parameters | 8,064 |
| Total | 29,990,784 |

### Financial-specific modifications I strongly recommend

- Financial-aware tokenizer

- Financial reasoning supervision

- Numerical reliability

### final proposed research architecture

FinancialGPT-30M

Proposed model

29.99M

Approximate trainable parameters

10

Transformer layers

384

Hidden dimension

6

Attention heads

2,048

Context length

1,024

SwiGLU intermediate dimension

32K

Vocabulary

Architecture components

- Decoder-only Transformer
- Causal Multi-Head Attention
- RoPE
- RMSNorm
- SwiGLU
- Weight tying
- Financial-aware tokenizer
- Financial reasoning supervision

## Three possible approaches for your research

This is where I see three interesting experimental directions.

- Approach A — Pure Transformer

No external calculatorFinancial values

Transformer

Financial ratios + interpretations

The model learns the entire mapping from examples.

Advantage: Simple architecture and direct end-to-end learning.

Limitation: Arithmetic reliability and generalization may be poor.

- Approach B — Transformer with numerical supervision

Interesting research directionFinancial values

Transformer

Formula + calculation + result + interpretation

The architecture remains a standard Transformer, but your dataset and training objectives emphasize correct numerical reasoning.

Advantage: Investigates whether numerical reasoning can emerge through carefully designed training.

- Approach C — Hybrid Transformer

Reliability-oriented alternativeFinancial values

Transformer selects formula

Numerical calculation

Transformer interprets result

A deterministic calculator handles arithmetic.

Advantage: More reliable numerical calculations.

Limitation: It is no longer a purely end-to-end language model.

## Project architecture

```
financial_transformer/
│
├── tokenizer/
│   └── financial_bpe/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── model/
│   ├── config.py
│   ├── embeddings.py
│   ├── attention.py
│   ├── feedforward.py
│   ├── transformer_block.py
│   └── transformer.py
│
├── financial_engine/
│   ├── __init__.py
│   ├── ratio_definitions.py
│   ├── calculator.py
│   ├── validator.py
│   ├── registry.py
│   └── formatter.py
│
├── inference/
│   ├── generate.py
│   ├── tool_router.py
│   └── pipeline.py
│
├── training/
│   ├── pretrain.py
│   ├── finetune.py
│   └── trainer.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── financial_metrics.py
│   └── calculation_accuracy.py
│
└── checkpoints/
```