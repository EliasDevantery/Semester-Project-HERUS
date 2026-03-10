import os
# os.chdir("/Users/simon/Documents/repo/emission_trends_drivers")

import gradio as gr
import pandas as pd

# ----------------------------------------------------------
# Load & preprocess data
# ----------------------------------------------------------

df_prop = pd.read_csv("data/solution_classifier/sentence_labels_propagated.csv")

# Load solutions (ID-based)
solutions_df = pd.read_excel(
    "data/climate_solutions_typology/climate_solution_typology_long_2.xlsx"
)

# 1. Update SOL_ID_TO_NAME to include category prefix:
SOL_ID_TO_NAME = dict(
    zip(
        solutions_df["solution_id"],
        solutions_df["Services/Provisions"] + ": " + solutions_df["solution_name"]
    )
)
SOL_NAME_TO_ID = {v: k for k, v in SOL_ID_TO_NAME.items()}

ALL_SOLUTION_IDS = list(SOL_ID_TO_NAME.keys())
ALL_SOLUTION_NAMES = list(SOL_ID_TO_NAME.values())

# Map solution_name → solution_id
df_prop["solution_id"] = df_prop["solution_name"].map(SOL_NAME_TO_ID)

# Collapse per sentence
df_labels = (
    df_prop.groupby(["openalex_id", "sentence"])
           .agg({
               "score": list,
               "solution_id": lambda x: list(
                   df_prop.loc[x.index, "solution_id"][df_prop.loc[x.index, "label"] == 1]
               )
           })
           .reset_index()
)
df_labels["sent_index"] = df_labels.groupby("openalex_id").cumcount()

# Build abstract-level structure
abstracts = (
    df_labels.groupby("openalex_id")
             .apply(lambda g: g.sort_values("sent_index")
                    [["sentence", "solution_id", "score"]]
                    .to_dict(orient="records"))
             .reset_index(name="sentences")
)

# ----------------------------------------------------------
# Output storage (append-only, safe)
# ----------------------------------------------------------

SAVE_PATH = "data/solution_classifier/manual_annotations_clean.csv"

# Create empty file ONLY if not exist:
if not os.path.exists(SAVE_PATH):
    pd.DataFrame(columns=[
        "openalex_id",
        "sentence_id",
        "sentence",
        "score",
        "default_propagated_ids",
        "selected_solutions",
        "annotated_flag"
    ]).to_csv(SAVE_PATH, index=False)


# ----------------------------------------------------------
# Find where user left off
# ----------------------------------------------------------

def get_resume_index():
    """Find the first non-annotated abstract index."""
    try:
        df_saved = pd.read_csv(SAVE_PATH)
        annotated_ids = set(df_saved["openalex_id"].unique())

        for i in range(len(abstracts)):
            if abstracts.iloc[i]["openalex_id"] not in annotated_ids:
                return i
        return len(abstracts)  # All done
    except Exception:
        return 0


# ----------------------------------------------------------
# Append-only writing function
# ----------------------------------------------------------

def record_sentence(abstract_idx, sentence_idx, selected_ids, annotated_flag):
    """Append a single sentence row to the output CSV."""
    openalex_id = abstracts.iloc[abstract_idx]["openalex_id"]
    entry = abstracts.iloc[abstract_idx]["sentences"][sentence_idx]

    sentence = entry["sentence"]
    score = max(entry["score"]) if entry["score"] else 0
    default_ids = entry["solution_id"]

    row = pd.DataFrame([{
        "openalex_id": openalex_id,
        "sentence_id": sentence_idx,
        "sentence": sentence,
        "score": score,
        "default_propagated_ids": ";".join(map(str, default_ids)),
        "selected_solutions": ";".join(map(str, selected_ids)),
        "annotated_flag": annotated_flag
    }])

    # Append to file
    row.to_csv(SAVE_PATH, mode="a", header=False, index=False)


# ----------------------------------------------------------
# Color & abstract rendering
# ----------------------------------------------------------

def score_to_color(score):
    norm = min(max(score, 0), 1)
    r = 255
    g = int(255 - 195 * norm)
    b = int(100 - 40 * norm)
    return f"rgb({r},{g},{b})"

def render_abstract(sent_list, active_idx, sim_thr):
    html = "<div style='font-size:16px; line-height:1.8;'>"
    for i, entry in enumerate(sent_list):
        sentence = entry["sentence"]
        score = max(entry["score"]) if entry["score"] else 0
        grey = score < sim_thr

        score_html = ""
        if entry["score"]:
            color = score_to_color(score)
            score_html = f"<span style='background:{color};padding:2px 6px;border-radius:4px;margin-left:6px;'>{score:.2f}</span>"

        style = "color:#bbb;" if grey else ""

        if i == active_idx:
            html += f"<span style='background-color:#d6f0ff;padding:4px;border-radius:4px;{style}'><b>{sentence}</b>{score_html}</span> "
        else:
            html += f"<span style='{style}'>{sentence}{score_html}</span> "

    html += "</div>"
    return html


# ----------------------------------------------------------
# progress bar
# ----------------------------------------------------------

def render_progress_bar(current_idx, total):
    """Scrollable progress bar where the current element is centered."""

    try:
        df_saved = pd.read_csv(SAVE_PATH)
        annotated_ids = set(df_saved["openalex_id"].unique())
    except Exception:
        annotated_ids = set()

    # ---- SCROLLABLE WRAPPER ----
    html = """
    <div id="progress-container"
         style="
            width: 100%;
            overflow-x: auto;
            white-space: nowrap;
            padding: 8px 0;
            border-bottom: 1px solid #ddd;
            scroll-behavior: smooth;
         ">
    """

    # ---- BARS ----
    for i in range(total):
        openalex_id = abstracts.iloc[i]["openalex_id"]

        if openalex_id in annotated_ids:
            color = "#4CAF50"   # green
        elif i == current_idx:
            color = "#2196F3"   # blue
        else:
            color = "#ccc"      # grey

        html += f"""
        <div id="bar-{i}"
             title="Abstract {i+1}"
             style="
                display:inline-block;
                width:12px;
                height:20px;
                margin-right:4px;
                background:{color};
                border-radius:2px;
             ">
        </div>
        """

    html += "</div>"  # close bar container

    # ---- AUTO-CENTER JAVASCRIPT ----
    html += f"""
    <script>
        const container = document.getElementById('progress-container');
        const element = document.getElementById('bar-{current_idx}');
        if (container && element) {{
            const containerWidth = container.offsetWidth;
            const elementLeft = element.offsetLeft;
            const elementWidth = element.offsetWidth;
            const scrollTo = elementLeft - (containerWidth / 2) + (elementWidth / 2);
            container.scrollLeft = scrollTo;
        }}
    </script>
    """

    # ---- Legend ----
    html += """
    <div style="font-size:12px; color:#555; margin-top:4px;">
        <span style="margin-right:12px;">
            <span style="background:#4CAF50; padding:2px 6px; border-radius:2px;"></span> Annotated
        </span>
        <span style="margin-right:12px;">
            <span style="background:#2196F3; padding:2px 6px; border-radius:2px;"></span> Current
        </span>
        <span>
            <span style="background:#ccc; padding:2px 6px; border-radius:2px;"></span> Pending
        </span>
    </div>
    """

    return html


# ----------------------------------------------------------
# Core logic: load sentence
# ----------------------------------------------------------

def load_abstract(abstract_idx, sentence_idx, sim_thr):
    """Loads a single sentence view and debug info."""
    total_abstracts = len(abstracts)

    if abstract_idx >= total_abstracts:
        progress_html = render_progress_bar(abstract_idx, total_abstracts)
        return "All done!", gr.update(value=[], choices=[]), progress_html, "DONE"

    row = abstracts.iloc[abstract_idx]
    sent_list = row["sentences"]

    sentence_idx = min(sentence_idx, len(sent_list) - 1)
    entry = sent_list[sentence_idx]

    score = max(entry["score"]) if entry["score"] else 0

    # Propagated labels for high-sim sentences
    if score >= sim_thr:
        propagated_ids = entry["solution_id"]
        propagated_names = [
            SOL_ID_TO_NAME[i] for i in propagated_ids if i in SOL_ID_TO_NAME
        ]
    else:
        propagated_names = []

    checkbox_update = gr.update(
        value=propagated_names,
        choices=propagated_names
    )

    html = render_abstract(sent_list, sentence_idx, sim_thr)
    progress_html = render_progress_bar(abstract_idx, total_abstracts)

    # --- Stats ---
    df_saved = pd.read_csv(SAVE_PATH)

    try:
        num_abs = df_saved["openalex_id"].nunique()
        num_sent = len(df_saved)
    except Exception:
        num_abs, num_sent = 0, 0

    progress_text = f"**Abstract {abstract_idx + 1} / {total_abstracts}** | Sentence {sentence_idx + 1} / {len(sent_list)} | Saved: {num_sent} sentences, {num_abs} abstracts"

    return html, checkbox_update, progress_html, progress_text


# ----------------------------------------------------------
# Save and next functions
# ----------------------------------------------------------

def save_next_sentence(abstract_idx, sentence_idx, selected_names, sim_thr):
    next_idx = min(
        sentence_idx + 1,
        len(abstracts.iloc[abstract_idx]["sentences"]) - 1
    )
    return next_idx

def save_next_abstract(abstract_idx, sim_thr):
    """Save all sentences of the abstract, then move to next abstract."""
    sent_list = abstracts.iloc[abstract_idx]["sentences"]

    for sid, entry in enumerate(sent_list):
        score = max(entry["score"]) if entry["score"] else 0

        if score >= sim_thr:
            selected_ids = [i for i in entry["solution_id"] if i in SOL_ID_TO_NAME]
            annotated_flag = 1
        else:
            selected_ids = []
            annotated_flag = 0

        record_sentence(abstract_idx, sid, selected_ids, annotated_flag)

    return abstract_idx + 1, 0


def prev_sentence(abstract_idx, sentence_idx):
    """Go to previous sentence."""
    new_idx = max(sentence_idx - 1, 0)
    return new_idx

def prev_abstract(abstract_idx):
    """Go to previous abstract."""
    new_abstract_idx = max(abstract_idx - 1, 0)
    return new_abstract_idx, 0


def jump_to_abstract(jump_idx):
    """Jump to a specific abstract index."""
    if jump_idx is None:
        return gr.update(), gr.update()
    jump_idx = int(jump_idx)
    jump_idx = max(0, min(jump_idx, len(abstracts) - 1))
    return jump_idx, 0


# ----------------------------------------------------------
# UI
# ----------------------------------------------------------

# Get starting index (where user left off)
START_IDX = get_resume_index()

with gr.Blocks(css="""
    .scroll-panel {
        max-height: 75vh;
        overflow-y: auto;
        padding: 10px;
        border: 1px solid #ddd;
        border-radius: 8px;
        box-sizing: border-box;
    }
    #left_panel {
        display: block !important;
        flex-direction: column !important;
        min-width: 0 !important;
    }
""") as demo:

    gr.Markdown("## 🌱 Climate Solution Annotation Tool")

    # Progress bar at top
    progress_bar = gr.HTML()
    debug_box = gr.Markdown("")

    abstract_idx = gr.State(START_IDX)
    sentence_idx = gr.State(0)

    # Side-by-side layout
    with gr.Row():
        # LEFT: Abstract panel (scrollable)
        with gr.Column(scale=2, elem_id="left_panel", elem_classes=["scroll-panel"]):
            gr.Markdown("### Abstract")
            abstract_html = gr.HTML()

        # RIGHT: Controls panel (scrollable)
        with gr.Column(scale=1, elem_id="right_panel", elem_classes=["scroll-panel"]):
            gr.Markdown("### Solutions")
            checkbox = gr.CheckboxGroup(label="Selected solutions", choices=[])
            dropdown = gr.Dropdown(label="Add solution", choices=ALL_SOLUTION_NAMES, value=None)

            gr.Markdown("---")
            gr.Markdown("### Settings")
            sim_slider = gr.Slider(
                label="Minimum similarity threshold",
                minimum=0.0,
                maximum=1.0,
                value=0.3,
                step=0.01
            )

            gr.Markdown("---")
            gr.Markdown("### Navigation")

            # Sentence navigation
            with gr.Row():
                prev_sent_btn = gr.Button("← Prev Sentence", size="sm")
                next_sent_btn = gr.Button("Next Sentence →", size="sm")

            # Abstract navigation
            with gr.Row():
                prev_abs_btn = gr.Button("← Prev Abstract", size="sm")
                next_abs_btn = gr.Button("Save + Next Abstract →", size="sm", variant="primary")

            gr.Markdown("---")
            gr.Markdown("### Jump to Abstract")
            abstract_choices = [f"Abstract {i+1}" for i in range(len(abstracts))]
            jump_dropdown = gr.Dropdown(
                label="Select abstract",
                choices=abstract_choices,
                value=f"Abstract {START_IDX + 1}",
                type="index"
            )

    # Event handlers
    def add_solution(selected, new):
        if not selected:
            selected = []
        if new and new not in selected:
            selected.append(new)
        return gr.update(value=selected, choices=selected)

    dropdown.select(add_solution, [checkbox, dropdown], checkbox)

    # Jump dropdown
    jump_dropdown.select(
        jump_to_abstract,
        [jump_dropdown],
        [abstract_idx, sentence_idx]
    ).then(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

    # Initial load
    demo.load(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

    # Sentence navigation
    prev_sent_btn.click(
        prev_sentence,
        [abstract_idx, sentence_idx],
        sentence_idx
    ).then(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

    next_sent_btn.click(
        save_next_sentence,
        [abstract_idx, sentence_idx, checkbox, sim_slider],
        sentence_idx
    ).then(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

    # Abstract navigation
    prev_abs_btn.click(
        prev_abstract,
        [abstract_idx],
        [abstract_idx, sentence_idx]
    ).then(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

    next_abs_btn.click(
        save_next_abstract,
        [abstract_idx, sim_slider],
        [abstract_idx, sentence_idx]
    ).then(
        load_abstract,
        [abstract_idx, sentence_idx, sim_slider],
        [abstract_html, checkbox, progress_bar, debug_box]
    )

demo.launch()
