# Churn Rule Explorer

A small Streamlit demo for the project "Selecting Short, Non-Redundant and Reliable Association-Rule Lists for Customer Churn Targeting".
It fits the rule-selection methods (PSG-M and baselines) on the chosen dataset and shows the resulting contact list.

Github repository: https://github.com/qchau0202/churn-rule-explorer  
Full report: [report/523k0002_523k0013_523k0026_report.pdf](report/523k0002_523k0013_523k0026_report.pdf)
Demo link: https://churn-rule-explorer.streamlit.app/

### Group 1:
- Ly Hung Quoc Chau - 523k0002
- Duong Thanh Long - 523k0013
- Le Huu Thanh - 523k0026

## Run

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Streamlit 1.42 or newer is required (tested on 1.42 and 1.68). Use the virtual environment above rather than a global Python, so the pinned versions are used.

The first fit on Telco takes about 8 seconds; results are cached afterwards.

## Structure

    app.py                 user interface
    src/engine.py          FP-Growth, productivity and stability filters, selection methods (from the notebook)
    src/data.py            dataset loading and preparation
    src/charts.py          Plotly figures
    data/                  the three datasets as CSV
    assets/                precomputed cross-validation results from the notebook
    report/                full project report (PDF)
    figures/               figures generated for the report (f01.png–f14.png)
    tests/test_engine.py   checks that the notebook's held-out result is reproduced

## Report Summary

The [full report](report/523k0002_523k0013_523k0026_report.pdf) studies how to select a short list of churn rules that is non-redundant, free of uninformative conditions, and reliable on unseen customers across three datasets (IBM Telco, `mlc_churn`, and Bank).

- **Why lift and overlap filtering are not enough.** Top-10 lift rules on Telco repeat one profile (mean pairwise Jaccard 0.611) and cover only 30.3% of training churners. A Jaccard overlap filter lowers overlap to 0.242, but admits uninformative attributes (`gender` in 2 of 10 real rules, and injected random attributes in 41% of rules). The Holm-adjusted productivity test eliminates random and weak attributes completely.

  ![Pairwise Jaccard overlap of top-10 lift rules vs Jaccard filter](figures/f06.png)
  ![Uninformative conditions in selected rules (noise experiment)](figures/f09.png)

- **Main comparison & ablation (5×5-fold CV).** A per-rule precision floor does not control the precision of the union: greedy coverage (`PSG`) and weighted covering miss the floor in every Telco and Bank fold. Adding a marginal precision floor (`PSG-M`) meets the floor in 80% of Telco folds and 100% of `mlc_churn` and Bank folds using 1.2–3.0 rules, at a cost in coverage (Telco: 66.5% recall at 0.544 precision vs 88.0% / 0.433 for `PSG`; a random forest flagging the same share reaches 69.9%). Once the marginal floor is active, the productivity and stability filters shorten rules and drop noise rather than changing precision or recall.

  ![Precision vs churners covered across Telco, mlc_churn, and Bank](figures/f07.png)
  ![Component ablation: productivity, stability, and marginal floor](figures/f08.png)

- **Matched operating points & break-even cost.** Varying the floor multiplier `L ∈ [1.25, 2.5]` shows that at matched precision, `PSG-M` is not better than greedy selection with the marginal floor alone (`G-M`). Under a break-even floor `τ = 1/R`, `PSG-M` maintains non-negative net benefit across all tested value-to-cost ratios `R`, while an exploratory net-benefit variant (`PSG-B`) scores higher on Telco.

  ![Recall-precision curves over L across the three datasets](figures/f13.png)
  ![Illustrative net benefit against value-to-cost ratio R on Telco](figures/f14.png)

- **Held-out Telco rule list.** On the 80/20 test split, `PSG-M` selects 3 rules covering 63.9% of test churners at 0.525 precision (vs floor 0.531); a single rule (`Fiber & Contract=M2M`) accounts for 222 of the 239 covered churners.

  ![PSG-M rule list on the Telco held-out test split](figures/f12.png)

<details>
<summary>Additional report figures (EDA, pattern mining, stability &amp; sensitivity)</summary>

- **Class balance and numeric attributes (Telco)**
  ![Class distribution and numeric attributes by churn](figures/f01.png)
- **Feature associations (Cramér's V) and churn rate by key drivers**
  ![Association with churn and churn rate by key drivers](figures/f02.png)
- **Equal-width vs equal-frequency binning of `tenure`**
  ![Equal-width vs equal-frequency binning of tenure](figures/f03.png)
- **Frequent itemset mining runtime and pattern explosion**
  ![Mining runtime and pattern explosion](figures/f04.png)
- **Candidate rule distribution (support/lift and Kulczynski/imbalance ratio)**
  ![Churn rules: support vs lift and Kulczynski vs imbalance ratio](figures/f05.png)
- **Bootstrap stability of flagged customers vs exact rule sets**
  ![Stability across bootstrap samples](figures/f10.png)
- **Sensitivity of recall and precision to budget K and multiplier L**
  ![Sensitivity to K and L](figures/f11.png)

</details>

## Test

    pytest -q

## Notes

- Live results use a stratified 80/20 split (seed 42); all fitting happens on the 80% part.
- The trade-off, cost and evidence panels use cross-validation results exported by the notebook.
- Telco is a fictional provider, mlc_churn is artificial, and the Bank data has unverified origin.
