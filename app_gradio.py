"""Gradio explorer:  python app_gradio.py"""
import gradio as gr

import explorer as ex
from common import GROUP_COLOURS, GROUPS, REPRESENTATIONS, ROOT
from grid_generator import ARRANGEMENTS, item_at, positions, render
from visual_analysis import metadata

MAX_K = 12
LEGEND = " &nbsp; ".join(f"<span style='color:{c}'>■</span> {g}" for g, c in zip(GROUPS, GROUP_COLOURS))


def update(selected, name, arrangement, category, k, exclude):
    k = int(k)
    pos = positions(arrangement, name)
    top, table = ex.neighbour_table(selected, name, k, exclude)
    players = []
    for slot in range(MAX_K):
        if slot < len(top):
            j = int(top[slot])
            players.append(gr.update(visible=True, value=ex.audio_path(j), label=f"{slot + 1}. {ex.label(j)}"))
        else:
            players.append(gr.update(visible=False, value=None))
    gallery = [(ex.thumb_path(int(j)), f"{r}. {metadata().category[j]}") for r, j in enumerate(top, 1)]
    return [render(pos, selected, top, category), f"### {ex.label(selected)}",
            ex.thumb_path(selected), ex.audio_path(selected), ex.details(selected),
            gallery, table, ex.comparison_table(selected, k, exclude), *players]


def click(name, arrangement, selected, evt: gr.SelectData):
    hit = item_at(positions(arrangement, name), *evt.index)
    return selected if hit is None else hit


with gr.Blocks(title="Sound Atlas") as demo:
    gr.Markdown("# Sound Atlas\nDo sounds that *look* alike *sound* alike? 2,000 clips from ESC-50. "
                "**Click any tile** to hear it and see its nearest neighbours.\n\n" + LEGEND)
    selected = gr.State(0)
    with gr.Row():
        name = gr.Dropdown([(v, k) for k, v in REPRESENTATIONS.items()], value="yamnet", label="Representation")
        arrangement = gr.Dropdown([(v, k) for k, v in ARRANGEMENTS.items()], value="map", label="Arrangement")
        category = gr.Dropdown(ex.categories(), value="All", label="Spotlight a category")
        k = gr.Slider(3, MAX_K, value=8, step=1, label="Neighbours")
        exclude = gr.Checkbox(True, label="Skip clips from the same recording")
    with gr.Row():
        random_button = gr.Button("Surprise me")
        jump = gr.Dropdown(metadata().item_id.tolist(), value=None, label="Jump to item ID")
    with gr.Row():
        with gr.Column(scale=3):
            grid = gr.Image(type="pil", label="Grid (click a tile)", interactive=False, format="png")
        with gr.Column(scale=2):
            title = gr.Markdown()
            spectrogram = gr.Image(label="Spectrogram (time →, frequency ↑)", height=260)
            audio = gr.Audio(label="Selected clip", type="filepath")
            info = gr.Dataframe(interactive=False)
    gallery = gr.Gallery(label="Nearest neighbours", columns=6, height="auto")
    with gr.Row():
        players = []
        for _ in range(MAX_K):
            players.append(gr.Audio(type="filepath", visible=False, min_width=220))
    with gr.Accordion("Neighbour details", open=False):
        table = gr.Dataframe(interactive=False)
    with gr.Accordion("What changes if the representation changes?", open=True):
        comparison = gr.Dataframe(interactive=False)

    inputs = [selected, name, arrangement, category, k, exclude]
    outputs = [grid, title, spectrogram, audio, info, gallery, table, comparison, *players]
    grid.select(click, [name, arrangement, selected], selected).then(update, inputs, outputs)
    random_button.click(lambda: int(__import__("random").randrange(len(metadata()))), None, selected) \
        .then(update, inputs, outputs)
    jump.input(lambda v: int(metadata().item_id.tolist().index(v)), jump, selected).then(update, inputs, outputs)
    for control in (name, arrangement, category, exclude):
        control.change(update, inputs, outputs)
    k.release(update, inputs, outputs)
    demo.load(update, inputs, outputs)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), allowed_paths=[str(ROOT / "data")])
