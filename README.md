# KENTE

**Revealing the hidden structure of data.**

KENTE is an interactive exploratory data analysis tool that transforms a dataset into a visual map of relationships, clusters, and dependencies between variables. Instead of manually running dozens of exploratory steps, users upload a CSV and receive an immediate structural explanation of their data.

The name comes from Kente cloth, a traditional Ghanaian textile where individual threads weave together to form complex, meaningful patterns — just as KENTE reveals how individual variables connect to form the structure of a dataset.

## The Problem

When working with a new dataset, analysts face a common set of questions: Which variables are truly related? Which relationships are direct and which are mediated through other variables? Are there hidden subgroups in the data? Are some variables redundant?

Answering these questions typically requires hours of manual exploratory analysis across multiple tools and techniques. Most of this work follows the same pattern every time, yet there are few tools that unify these steps into a single coherent view.

## What KENTE Does

KENTE combines multiple analytical lenses into one interactive workflow:

**Correlation analysis** identifies which variables move together and flags potentially redundant pairs. **Conditional dependence estimation** uses the graphical lasso to recover the precision matrix, revealing direct relationships that persist after accounting for all other variables — separating genuine structure from spurious associations. **PCA and clustering** expose structure among observations, identifying subgroups and outliers in reduced space.

Beyond standard EDA, KENTE introduces several features designed to surface findings that traditional tools miss:

- **Structural Contradictions** — automatically detects *phantom links* (variables that appear correlated but have no direct dependency) and *hidden links* (variables with weak correlation but strong direct dependency). These are often the most interesting findings in a dataset.
- **Influence Propagation** — visualizes how a shock to one variable ripples through the conditional dependence network, hop by hop, showing which variables are reached and which are structurally isolated.
- **Possible Worlds Sandbox** — creates what-if scenarios that are statistically consistent with the learned structure, showing how the system would be expected to shift if a target variable changes.
- **Stability Selection** — validates which edges in the dependency network persist across random subsamples, distinguishing robust structure from sample-specific artifacts.

## Analysis Sections

| # | Section | What It Shows |
|---|---------|---------------|
| 1 | Dataset Overview | Row/column counts, missing values, basic diagnostics |
| 2 | Dataset Type Inference | Automatic detection of classification vs regression vs unsupervised tasks |
| 3 | Correlation Overview | Highly correlated pairs, redundant variables, interactive heatmap |
| 4 | Direct Relationships Between Variables | Conditional dependence network via graphical lasso with lambda tuning |
| 5 | Structure Between Observations | PCA projection, K-Means clustering, outlier and duplicate detection |
| 6 | Structural Contradictions | Phantom links and hidden links between correlation and conditional dependence |
| 7 | Structural Summary | Hub, peripheral, and bridge variables in the dependency network |
| 8 | Influence Propagation | Shock propagation paths through the conditional dependence graph |
| 9 | Possible Worlds Sandbox | What-if scenario exploration with consistency scoring |
| 10 | Dataset Readiness | Composite quality score based on missingness, duplicates, redundancy, and stability |
| 11 | Key Insights | Auto-generated summary of structural findings |
| 12 | Downloadable Report | Full analysis export as a text file |

## Technical Approach

KENTE estimates a sparse Gaussian graphical model using the graphical lasso. The sample covariance matrix is often poorly conditioned or singular when the number of variables approaches the number of observations, making direct inversion impossible. The graphical lasso applies L1 regularization to the precision matrix, enforcing sparsity that ensures the inverse exists while producing an interpretable dependency structure.

The regularization parameter lambda controls the tradeoff between density and sparsity. KENTE provides cross-validation to suggest a starting lambda and stability selection (repeated subsampling across 20 iterations at 80% sample fraction) to validate edge robustness. Users can also tune lambda manually via an interactive slider and observe the network update in real time.

Observation structure is analyzed through PCA (projecting to 2 components) and K-Means clustering in standardized space. Betweenness centrality identifies bridge variables that connect otherwise separate regions of the dependency graph.

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/kente.git
cd kente
pip install -r requirements.txt
streamlit run kente_app.py
```

## Requirements

```
streamlit
pandas
numpy
seaborn
matplotlib
networkx
plotly
scikit-learn
pyvis
```

## Project Structure

```
kente/
├── kente_app.py          # Main Streamlit application
├── kente_banner.png      # Header banner image (optional)
├── requirements.txt      # Python dependencies
└── README.md
```

## Future Directions

Possible extensions include automatic feature redundancy detection, causal relationship hints, dataset complexity estimation, trainability assessment, and automatic model suggestions.

## Author

Developed by Worlasi Kofi Dzam

---

*KENTE is designed to support careful dataset understanding through a unified exploratory workflow.*