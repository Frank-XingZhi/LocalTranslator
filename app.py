import gradio as gr
import json
import os

from core.srt_handler import load_subtitles, save_subtitles
from core.translator import translate

CONFIG_FILE = "config.json"


def run(file, src, tgt, model, style, batch, temp, out_dir, progress=gr.Progress()):
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    subs, texts, fmt = load_subtitles(file.name)

    def cb(i, total):
        progress(i/total, desc=f"{i}/{total}")

    result = translate(
        texts,
        src,
        tgt,
        model,
        cfg,
        style,
        int(batch),
        float(temp),
        progress_cb=cb
    )

    name = os.path.basename(file.name)
    base, ext = os.path.splitext(name)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{base}_{tgt}{ext}")

    save_subtitles(subs, result, out_path, fmt)

    return out_path


def build_ui():
    cfg = json.load(open(CONFIG_FILE, encoding="utf-8"))

    with gr.Blocks() as app:
        gr.Markdown("# SubtitleTranslator")

        file = gr.File()
        out_dir = gr.Textbox(value="outputs", label="输出目录")

        with gr.Row():
            src = gr.Dropdown([l["code"] for l in cfg["languages"]], value="ja")
            tgt = gr.Dropdown([l["code"] for l in cfg["languages"]], value="zh")

        model = gr.Dropdown(cfg["models"], value="translategemma-12b-it.Q4_K_M")

        batch = gr.Slider(1, 64, value=cfg["batch_size"], step=1, label="Batch")
        temp = gr.Slider(0, 1, value=cfg["temperature"], step=0.05)

        style = gr.Textbox(lines=5, label="Custom Prompt")

        btn = gr.Button("Start")

        out = gr.File()

        btn.click(
            run,
            inputs=[file, src, tgt, model, style, batch, temp, out_dir],
            outputs=out
        )

    return app