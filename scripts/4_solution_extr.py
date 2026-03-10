
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HPC-Optimized Solution Matching Pipeline
----------------------------------------
Embeds abstracts and solution seed phrases in batches on GPU (if available),
computes similarity, aggregates results, and stores outputs.
"""

import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sentence_transformers import SentenceTransformer, util
import torch

import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
from nltk.tokenize import sent_tokenize

similarity_threshold = 0

# ---------------------------------------------------------------------
# 0. Set working directory
# ---------------------------------------------------------------------
# os.chdir("/Users/simon/Documents/repo/emission_trends_drivers")
# os.chdir("/home/smontfor/emission_trends_drivers")
# print("Working directory set.")

# ---------------------------------------------------------------------
# 1. Load annotated data
# ---------------------------------------------------------------------
print("Loading annotated data...")
df = pd.read_csv("data/case_study_solutions/export-5.csv")
# df = df.iloc[:100]  # subset for testing
df["relevant"] = df["rel|1"]
print(f"Loaded {len(df)} abstracts, relevant count = {df['relevant'].sum()}")

# ---------------------------------------------------------------------
# 2. Load solution typology
# ---------------------------------------------------------------------
print("Loading climate solution typology...")
sol_df = pd.read_excel("data/climate_solutions_typology/climate_solution_typology_long_2.xlsx")
sol_df = sol_df[["solution_name", "definition"]].dropna()

# ---------------------------------------------------------------------
# 3. Convert search strings → seed phrases
# ---------------------------------------------------------------------
solution_seeds = {
    row.solution_name: [row.definition.strip()]
    for _, row in sol_df.iterrows()
}
print(f"Loaded {len(solution_seeds)} seed phrases (full-text solution definitions).")

# ---------------------------------------------------------------------
# 4. Load embedding model (GPU if available)
# ---------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading embedding model on {device}...")
model_name = "BAAI/bge-large-en-v1.5"
embedder = SentenceTransformer(model_name, device=device)

# ---------------------------------------------------------------------
# 5. Embed solution seed phrases (once)
# ---------------------------------------------------------------------
print("Embedding solution seed phrases...")
solution_emb = {sol: embedder.encode(phrases, convert_to_tensor=True, normalize_embeddings=True, device=device)
                for sol, phrases in solution_seeds.items()}

# ---------------------------------------------------------------------
# 6. Optimized abstract classification
# ---------------------------------------------------------------------
def classify_abstract(text, solution_emb, threshold=similarity_threshold):
    sentences = sent_tokenize(text)
    if len(sentences) == 0:
        return {"sentences": [], "sentence_hits": [], "abstract_solution_scores": {}}

    # batch encode all sentences at once
    sent_embs = embedder.encode(sentences, convert_to_tensor=True, normalize_embeddings=True, device=device)

    sentence_hits = []
    abstract_scores = {}

    # compute similarity for each solution in a vectorized way
    for sol, sol_embs in solution_emb.items():
        # cosine similarity: (num_sentences, num_seed_phrases)
        sim_matrix = util.cos_sim(sent_embs, sol_embs)
        sim_scores, _ = sim_matrix.max(dim=1)  # take max across seed phrases per sentence

        # threshold filtering
        hits_idx = (sim_scores >= threshold).nonzero(as_tuple=True)[0]
        for idx in hits_idx:
            sentence_hits.append((sentences[idx], {sol: float(sim_scores[idx])}))
            abstract_scores[sol] = max(abstract_scores.get(sol, 0), float(sim_scores[idx]))

    return {
        "sentences": sentences,
        "sentence_hits": sentence_hits,
        "abstract_solution_scores": abstract_scores
    }

# ---------------------------------------------------------------------
# 7. Process all abstracts
# ---------------------------------------------------------------------
print("Classifying abstracts...")
all_sentence_rows = []
all_abstract_rows = []

for idx, row in df.iterrows():
    result = classify_abstract(row["text"], solution_emb)

    # store per-sentence matches
    for sent, hits in result["sentence_hits"]:
        for sol, sc in hits.items():
            all_sentence_rows.append({
                "openalex_id": row["openalex_id"],
                "sentence": sent,
                "solution_name": sol,
                "score": sc,
                "relevant_label": row["relevant"]
            })

    # store per-abstract aggregated results
    all_abstract_rows.append({
        "openalex_id": row["openalex_id"],
        "solutions": list(result["abstract_solution_scores"].keys()),
        "scores": result["abstract_solution_scores"],
        "relevant_label": row["relevant"]
    })

print(f"Processed {len(all_abstract_rows)} abstracts.")
print(f"Extracted {len(all_sentence_rows)} solution-level sentence matches.")

# ---------------------------------------------------------------------
# 8. Save outputs
# ---------------------------------------------------------------------
outdir = Path("data/solution_classifier")
outdir.mkdir(exist_ok=True)

pd.DataFrame(all_sentence_rows).to_parquet(outdir / "sentence_matches.parquet")
pd.DataFrame(all_abstract_rows).to_parquet(outdir / "abstract_scores.parquet")

with open(outdir / "config_used.json", "w") as f:
    json.dump({
        "timestamp": datetime.now().isoformat(),
        "threshold": similarity_threshold,
        "model": model_name,
        "device": device,
        "solution_seeds": solution_seeds
    }, f, indent=2)

with open(outdir / "logs.txt", "w") as f:
    f.write(f"Run completed at {datetime.now()}\n")
    f.write(f"Processed {len(all_abstract_rows)} abstracts\n")
    f.write(f"Detected {len(all_sentence_rows)} matching sentences\n")

print("Done.")
