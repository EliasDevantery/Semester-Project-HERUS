import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Climate Annotator Pro", layout="wide")

# --- Paths ---
DATA_PROP = "data/solution_classifier/sentence_labels_propagated.csv"
DATA_EXCEL = "data/climate_solutions_typology/climate_solution_typology_long_2.xlsx"
SESSION_DIR = "data/sessions"
os.makedirs(SESSION_DIR, exist_ok=True)

# --- Load Data ---
@st.cache_data
def load_data():
    df_prop = pd.read_csv(DATA_PROP)
    sol_df = pd.read_excel(DATA_EXCEL)
    
    cat_col = "Services/Provisions" if "Services/Provisions" in sol_df.columns else "category"
    if cat_col in sol_df.columns:
        sol_df["full_name"] = sol_df[cat_col] + " - " + sol_df["solution_name"]
    else:
        sol_df["full_name"] = sol_df["solution_name"]
        
    id_to_name = dict(zip(sol_df["solution_id"], sol_df["full_name"]))
    
    name_only_to_id = dict(zip(sol_df["solution_name"], sol_df["solution_id"]))
    if "solution_name" in df_prop.columns:
        df_prop["solution_id"] = df_prop["solution_name"].map(name_only_to_id).fillna(df_prop.get("solution_id", 0))
    
    df_labels = df_prop.groupby(["openalex_id", "sentence"]).agg({
        "solution_id": list,
        "score": list,
        "label": list
    }).reset_index()
    
    df_labels["sent_index"] = df_labels.groupby("openalex_id").cumcount()
    abstracts = df_labels.groupby("openalex_id").apply(
        lambda g: g.sort_values("sent_index")[["sentence", "solution_id", "score", "label"]].to_dict(orient="records")
    ).reset_index(name="sentences")
    
    abstracts["title"] = abstracts["sentences"].apply(lambda x: " ".join(x[0]["sentence"].split()[:8]) + "..." if x else "No text")
    
    return abstracts, id_to_name, list(id_to_name.values())

abstracts, id_to_name, all_solution_names = load_data()

# --- Memory Management ---
def load_session_to_memory(path):
    st.session_state.annotations = {}
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            key = f"{row['openalex_id']}_{row['sentence_id']}"
            st.session_state.annotations[key] = {
                "openalex_id": row["openalex_id"],
                "sentence_id": row["sentence_id"],
                "sentence": row["sentence"],
                "score": row["score"],
                "selected_solutions": str(row["selected_solutions"]) if pd.notna(row["selected_solutions"]) else ""
            }

# --- State Initialization ---
if "abs_idx" not in st.session_state: st.session_state.abs_idx = 0
if "sent_idx" not in st.session_state: st.session_state.sent_idx = 0
if "current_session" not in st.session_state: st.session_state.current_session = None
if "annotations" not in st.session_state: st.session_state.annotations = {}

# --- SESSIONS MANAGEMENT ---
st.sidebar.markdown("### 📁 Session Management")
existing_sessions = [f.replace(".csv", "") for f in os.listdir(SESSION_DIR) if f.endswith(".csv")]

with st.sidebar.expander("📂 Load Session"):
    selected_sess = st.selectbox("Select session:", [""] + existing_sessions, key="load_sess")
    if st.button("Load", use_container_width=True) and selected_sess:
        st.session_state.current_session = selected_sess
        st.session_state.abs_idx = 0
        st.session_state.sent_idx = 0
        load_session_to_memory(os.path.join(SESSION_DIR, f"{selected_sess}.csv"))
        st.rerun()

with st.sidebar.expander("✨ New Session"):
    new_sess_name = st.text_input("New session title:")
    if st.button("Create & Start", use_container_width=True) and new_sess_name:
        st.session_state.current_session = new_sess_name
        st.session_state.abs_idx = 0
        st.session_state.sent_idx = 0
        st.session_state.annotations = {}
        st.rerun()

with st.sidebar.expander("🗑️ Delete Session"):
    del_sess_name = st.selectbox("Select to delete:", [""] + existing_sessions, key="del_sess")
    if st.button("Delete (Warning)", use_container_width=True) and del_sess_name:
        path_to_delete = os.path.join(SESSION_DIR, f"{del_sess_name}.csv")
        if os.path.exists(path_to_delete): os.remove(path_to_delete)
        if st.session_state.current_session == del_sess_name:
            st.session_state.current_session = None
            st.session_state.annotations = {}
        st.rerun()

active_session = st.session_state.current_session
if not active_session:
    st.warning("👈 Please click on 'New Session' or 'Load Session' in the sidebar to begin.")
    st.stop()

save_path = os.path.join(SESSION_DIR, f"{active_session}.csv")

# --- GLOBAL SAVE BUTTON ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 💾 Save Progress")
if st.sidebar.button("Save Session to File", type="primary", use_container_width=True):
    if st.session_state.annotations:
        df_save = pd.DataFrame(list(st.session_state.annotations.values()))
        df_save.to_csv(save_path, index=False)
        st.sidebar.success("Saved successfully!")
    else:
        st.sidebar.info("Nothing to save yet.")

# --- HEADER & PROGRESS BAR ---
annotated_ids = set([v["openalex_id"] for v in st.session_state.annotations.values()])

st.markdown(f"**Session:** `{active_session}` | **Abstract {st.session_state.abs_idx + 1} / {len(abstracts)}** | Saved sentences: {len(st.session_state.annotations)}")

html_bar = '<div style="display: flex; gap: 2px; overflow-x: auto; padding: 5px 0 15px 0; width: 100%;">'
for i in range(len(abstracts)):
    o_id = abstracts.iloc[i]["openalex_id"]
    color = "#4CAF50" if o_id in annotated_ids else ("#2196F3" if i == st.session_state.abs_idx else "#e0e0e0")
    html_bar += f'<div style="min-width: 6px; height: 15px; background-color: {color}; border-radius: 2px;" title="Abstract {i+1}"></div>'
html_bar += '</div>'
st.markdown(html_bar, unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    if st.button("⬅️ Previous Abstract", use_container_width=True):
        st.session_state.abs_idx = max(0, st.session_state.abs_idx - 1)
        st.session_state.sent_idx = 0
        st.rerun()
with col2:
    abstract_choices = [f"{i+1} - {row['title']}" for i, row in abstracts.iterrows()]
    selected_dropdown = st.selectbox("Go to:", abstract_choices, index=st.session_state.abs_idx, label_visibility="collapsed")
    selected_idx = abstract_choices.index(selected_dropdown)
    if selected_idx != st.session_state.abs_idx:
        st.session_state.abs_idx = selected_idx
        st.session_state.sent_idx = 0
        st.rerun()
with col3:
    if st.button("Next Abstract ➡️", use_container_width=True):
        st.session_state.abs_idx = min(len(abstracts) - 1, st.session_state.abs_idx + 1)
        st.session_state.sent_idx = 0
        st.rerun()

st.markdown("---")

# --- MAIN INTERFACE ---
current_row = abstracts.iloc[st.session_state.abs_idx]
sent_list = current_row["sentences"]

# Pre-calculate active sentence data for both columns
active_entry = sent_list[st.session_state.sent_idx]
sols = active_entry["solution_id"] if active_entry["solution_id"] else []
scores = active_entry["score"] if active_entry["score"] else []
labels_s2 = active_entry["label"] if active_entry["label"] else []
active_score = max(scores) if scores else 0

col_text, col_annot = st.columns([3, 2])

# Render Right Column first logically so we can get confirmed_names for the Left Column
with col_annot:
    st.markdown("### 🏷️ Labels")
    sim_thr = st.slider("Similarity Threshold", 0.0, 1.0, 0.3, 0.01)
    
    predictions = list(zip(sols, scores, labels_s2))
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    confirmed_names = []
    conf_html = ""
    drop_html = ""
    
    for sol_id, score, is_confirmed in predictions:
        if score >= sim_thr:
            sol_name = id_to_name.get(sol_id, "Unknown")
            item_html = f"<div style='margin-bottom: 4px; font-size: 0.9em;'>• <b>{sol_name}</b> ({score:.2f})</div>"
            
            if is_confirmed == 1:
                conf_html += item_html
                confirmed_names.append(sol_name)
            else:
                drop_html += item_html

    st.info(f"**Selected Sentence:**\n\n{active_entry['sentence']}")
    
    st.markdown("#### 🤖 Predicted Labels")
    st.markdown("<div style='background-color: #e8f5e9; padding: 8px; border-radius: 5px; border-left: 3px solid #4CAF50; margin-bottom: 10px;'><b>✅ Confirmed</b><br>" + (conf_html if conf_html else "<i>None</i>") + "</div>", unsafe_allow_html=True)
    
    with st.expander("⚠️ Dropped Labels (Click to view)"):
        st.markdown("<div style='background-color: #fff3e0; padding: 8px; border-radius: 5px; border-left: 3px solid #ff9800;'>" + (drop_html if drop_html else "<i>None</i>") + "</div>", unsafe_allow_html=True)

# Render Left Column
with col_text:
    st.markdown("### 📄 Abstract Text")
    
    html_content = ""
    for i, entry in enumerate(sent_list):
        scores_i = entry["score"] if entry["score"] else []
        max_score_i = max(scores_i) if scores_i else 0
        score_tag = f" <span style='color: #666; font-size: 0.85em; font-weight: bold;'>[{max_score_i:.2f}]</span>"

        if i == st.session_state.sent_idx:
            html_content += f"<span style='background-color:#fff000; font-weight:bold; padding:2px 4px; border-radius:3px;'>{entry['sentence']}{score_tag}</span> "
        else:
            html_content += f"<span>{entry['sentence']}{score_tag}</span> "
    
    st.markdown(f"<div style='line-height:1.8; font-size:16px; padding: 10px; border: 1px solid #ddd; border-radius: 5px;'>{html_content}</div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    c_prev, c_info, c_next = st.columns([1, 1, 1])
    with c_prev:
        if st.button("🔼 Prev Sentence", use_container_width=True) and st.session_state.sent_idx > 0:
            st.session_state.sent_idx -= 1
            st.rerun()
    with c_info:
        st.markdown(f"<div style='text-align:center; padding-top:10px;'><b>Sentence {st.session_state.sent_idx + 1} / {len(sent_list)}</b></div>", unsafe_allow_html=True)
    with c_next:
        if st.button("🔽 Next Sentence", use_container_width=True) and st.session_state.sent_idx < len(sent_list) - 1:
            st.session_state.sent_idx += 1
            st.rerun()

    # Move Manual Annotation strictly to the bottom of the left column
    st.markdown("---")
    st.markdown("### ✍️ Manual Annotation")

    curr_key = f"{current_row['openalex_id']}_{st.session_state.sent_idx}"
    if curr_key in st.session_state.annotations:
        saved_str = st.session_state.annotations[curr_key]["selected_solutions"]
        default_selection = saved_str.split(";") if saved_str else []
        default_selection = [x for x in default_selection if x in all_solution_names]
    else:
        default_selection = confirmed_names

    selected_sols = st.multiselect(
        "Select labels:", 
        options=all_solution_names, 
        default=default_selection,
        key=f"ms_{curr_key}",
        label_visibility="collapsed"
    )

    st.session_state.annotations[curr_key] = {
        "openalex_id": current_row["openalex_id"],
        "sentence_id": st.session_state.sent_idx,
        "sentence": active_entry["sentence"],
        "score": active_score,
        "selected_solutions": ";".join(selected_sols)
    }