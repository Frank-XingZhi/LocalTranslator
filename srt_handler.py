import pysrt
import pysubs2

def load_subtitles(path):
    if path.endswith(".srt"):
        subs = pysrt.open(path)
        texts = [s.text for s in subs]
        return subs, texts, "srt"
    else:
        subs = pysubs2.load(path)
        texts = [line.text for line in subs]
        return subs, texts, "other"


def save_subtitles(subs, texts, path, fmt):
    # 🔴 防御性校验（必须）
    if len(texts) != len(subs):
        print(f"[WARN] 修正长度: {len(texts)} -> {len(subs)}")

        if len(texts) < len(subs):
            texts = texts + [""] * (len(subs) - len(texts))
        else:
            texts = texts[:len(subs)]

    if fmt == "srt":
        for i, s in enumerate(subs):
            s.text = texts[i]
        subs.save(path, encoding="utf-8")
    else:
        for i, s in enumerate(subs):
            s.text = texts[i]
        subs.save(path)