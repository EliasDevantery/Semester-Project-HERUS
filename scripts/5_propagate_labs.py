import os
import pandas as pd

# os.chdir("/Users/simon/Documents/repo/emission_trends_drivers")

# ------------------------------------------------
# Load abstract-level labels
# ------------------------------------------------
df_abs = pd.read_csv("data/case_study_solutions/export-5.csv")

# Filter all solution columns
solution_cols = [c for c in df_abs.columns if c.startswith("sol|")]

# ------------------------------------------------
# Load sentence-level similarity output
# (each sentence appears multiple times with different solutions)
# ------------------------------------------------
df_sent = pd.read_parquet("data/solution_classifier/sentence_matches.parquet")
df_sent = df_sent[["openalex_id", "sentence", "solution_name", "score"]]

# ------------------------------------------------
# Load master solution list (long format)
# solution_id → solution_name
# ------------------------------------------------
sol_master = pd.read_excel(
    "data/climate_solutions_typology/climate_solution_typology_long_2.xlsx"
)

# Build sol|x → solution_name mapping
solution_map = {
    f"sol|{row.solution_id}": row.solution_name
    for _, row in sol_master.iterrows()
}

# ------------------------------------------------
# Convert export-5 to long format
# sol|x → solution_name
# ------------------------------------------------
df_long = df_abs.melt(
    id_vars=["openalex_id", "text"],
    value_vars=solution_cols,
    var_name="solution_col",
    value_name="label"
)

# Add solution_name to df_long
df_long["solution_name"] = df_long["solution_col"].map(solution_map)

# If some sol|x > sol_master rows exist:
df_long = df_long.dropna(subset=["solution_name"])

# Keep only labels = 1
df_long = df_long[df_long["label"] == 1].copy()

# ------------------------------------------------
# Propagate abstract-level labels → all sentences
# ------------------------------------------------
df_prop = df_sent.merge(
    df_long[["openalex_id", "solution_name", "label"]],
    on=["openalex_id", "solution_name"],
    how="left"
)

# sentences that were not part of an abstract's solution get label=0
df_prop["label"] = df_prop["label"].fillna(0).astype(int)

# ------------------------------------------------
# Save output
# ------------------------------------------------
out_path = "data/solution_classifier/sentence_labels_propagated.csv"
df_prop.to_csv(out_path, index=False)
print(df_prop)

print(f"\n✓ Saved propagated sentence labels to:\n  {out_path}")
print(f"Rows: {len(df_prop):,}")
