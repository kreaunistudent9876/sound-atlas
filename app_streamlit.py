"""Streamlit explorer:  streamlit run app_streamlit.py"""
import random

import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import explorer as ex
from common import GROUP_COLOURS, GROUPS, REPRESENTATIONS
from grid_generator import ARRANGEMENTS, item_at, positions, render
from visual_analysis import metadata

st.set_page_config(page_title="Sound Atlas", layout="wide")
state = st.session_state
state.setdefault("selected", 0)
state.setdefault("last_click", None)

with st.sidebar:
    st.header("Controls")
    name = st.selectbox("Representation", list(REPRESENTATIONS), format_func=REPRESENTATIONS.get)
    arrangement = st.selectbox("Arrangement", list(ARRANGEMENTS), index=3, format_func=ARRANGEMENTS.get)
    category = st.selectbox("Spotlight a category", ex.categories())
    k = st.slider("Neighbours", 3, 12, 8)
    exclude = st.checkbox("Skip clips from the same recording", True)
    if st.button("Surprise me"):
        state.selected = random.randrange(len(metadata()))
    jump = st.selectbox("Jump to item ID", metadata().item_id, index=None)
    if jump and jump != state.get("last_jump"):
        state.selected = int(metadata().item_id.tolist().index(jump))
    state.last_jump = jump
    st.markdown("<br>".join(f"<span style='color:{c}'>■</span> {g}" for g, c in zip(GROUPS, GROUP_COLOURS)),
                unsafe_allow_html=True)

st.title("Sound Atlas")
st.caption("Do sounds that look alike sound alike? 2,000 clips from ESC-50. Click any tile.")

pos = positions(arrangement, name)
top, table = ex.neighbour_table(state.selected, name, k, exclude)
grid = render(pos, state.selected, top, category)

left, right = st.columns([3, 2])
with left:
    click = streamlit_image_coordinates(grid, use_column_width="always", key="grid")
    if click and click["unix_time"] != state.last_click:
        state.last_click = click["unix_time"]
        scale = grid.width / click["width"]  # the image is shown smaller than it is drawn
        hit = item_at(pos, click["x"] * scale, click["y"] * scale)
        if hit is not None:
            state.selected = hit
            st.rerun()
with right:
    i = state.selected
    st.subheader(ex.label(i))
    st.image(ex.thumb_path(i), caption="Spectrogram (time →, frequency ↑)", width=260)
    if ex.audio_path(i):
        st.audio(ex.audio_path(i))
    else:
        st.warning("Audio not found. See README, 'Get the data'.")
    st.dataframe(ex.details(i), hide_index=True, width="stretch")

st.subheader("Nearest neighbours")
for start in range(0, len(top), 4):
    for col, rank, j in zip(st.columns(4), range(start + 1, start + 5), top[start:start + 4]):
        col.image(ex.thumb_path(int(j)), caption=f"{rank}. {ex.label(int(j))}", width="stretch")
        if ex.audio_path(int(j)):
            col.audio(ex.audio_path(int(j)))
with st.expander("Neighbour details"):
    st.dataframe(table, hide_index=True, width="stretch")
st.subheader("What changes if the representation changes?")
st.dataframe(ex.comparison_table(state.selected, k, exclude), hide_index=True, width="stretch")
