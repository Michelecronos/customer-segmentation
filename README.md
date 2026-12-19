# E-commerce Customer Segmentation

An academic data mining portfolio project using unsupervised machine learning to explore customer purchasing patterns and inform marketing decisions. Adapted from my BSc (Hons) Computing coursework.

## Analytical workflow

1. Inspect transaction data, identify duplicates and missing values, and convert dates.
2. Explore distributions, outliers and correlations.
3. Aggregate transactions to customer level using purchase frequency, total spending, mean transaction-line value (labelled average order value in the original script), average discount, age and return rate.
4. Standardise features and compare K-Means with Ward-linkage hierarchical clustering.
5. Investigate cluster counts using inertia (elbow method) and silhouette scores.
6. Profile two selected clusters and compare their characteristics.

## Try the project

Install Python, open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
python customer_segmentation.py
```

The example CSV contains entirely **synthetic transactions**, not actual customer records. Close each plot to proceed to the next. The script prints model scores, cluster centres and customer profiles.

To analyse a suitable authorised CSV with the same columns, use:

```bash
python customer_segmentation.py --data path/to/transactions.csv
```

## Findings from the original academic investigation

The original investigation selected two segments: customers with relatively low spend, fewer transactions and a higher return rate; and higher-spending, more frequent purchasers with lower return rates. K-Means performed better on the silhouette metric than hierarchical clustering in that investigation. These patterns suggest possible engagement and retention strategies, not guaranteed marketing outcomes.

## Limitations

The included sample is illustrative and will not reproduce the academic dataset's scores. The original coursework dataset and report are not included. The script retains the academic choice of two clusters, rather than choosing the best count automatically. Mean line value is not necessarily mean invoice value; return rate is a proportion of transaction lines. Further validation, sensitivity analysis, fairness review and handling of missing or malformed values are needed before operational use.

**Tools:** Python · pandas · matplotlib · scikit-learn · SciPy
