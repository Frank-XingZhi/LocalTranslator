import re
import logging
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from .ollama_client import chat_ollama

# =========================
# 日志初始化
# =========================

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

log_file = os.path.join(
    LOG_DIR,
    f"translator_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# =========================
# 工具函数
# =========================

def normalize_repeats(text, max_repeat=5):
    """
    限制连续重复字符最多出现 max_repeat 次
    """
    return re.sub(r'(.)\1{' + str(max_repeat) + r',}', r'\1' * max_repeat, text)


def dedup(text):
    """
    二次保险（更激进的去重）
    """
    return re.sub(r'(.)\1{4,}', r'\1\1\1', text)


# =========================
# Prompt 构建
# =========================

def build_messages(batch, src, tgt, style_prompt):
    payload = ""
    for i, t in enumerate(batch):
        t = normalize_repeats(str(t))
        t = t.replace("\n", " ")
        payload += f"{i+1}. {t}\n"

    system = (
        f"Translate {src} to {tgt}.\n"
        "Output format STRICTLY:\n"
        "1|||translated text\n"
        "2|||translated text\n"
        "No explanation.\n"
        f"\nStyle:\n{style_prompt}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": payload}
    ]


# =========================
# 响应解析
# =========================

def parse_response(text, batch):
    lines = text.strip().split("\n")
    result = [""] * len(batch)

    for line in lines:
        match = re.match(r"(\d+)\|\|\|(.*)", line)
        if match:
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(batch):
                cleaned = match.group(2).strip()
                cleaned = normalize_repeats(cleaned)
                cleaned = dedup(cleaned)
                result[idx] = cleaned

    # fallback 填充
    for i in range(len(result)):
        if not result[i]:
            result[i] = normalize_repeats(batch[i])

    return result


# =========================
# 单 batch 处理（并发）
# =========================

def process_batch(batch, batch_id, src, tgt, model, config, style_prompt, temperature):
    max_retry = config.get("max_retries", 3)

    messages = build_messages(batch, src, tgt, style_prompt)

    for attempt in range(max_retry):
        try:
            logger.info(f"[Batch {batch_id}] Try {attempt+1}")

            raw = chat_ollama(messages, model, config, temperature)

            if not raw:
                logger.warning(f"[Batch {batch_id}] 空响应")
                continue

            logger.debug(f"[Batch {batch_id}] RAW:\n{raw}")

            parsed = parse_response(raw, batch)

            # 简单有效性判断（至少一半发生变化）
            valid = sum(1 for x, y in zip(parsed, batch) if x != y)

            if valid >= len(batch) // 2:
                return parsed

        except Exception as e:
            logger.warning(f"[Batch {batch_id}] Error: {e}")

    logger.warning(f"[Batch {batch_id}] Fallback 原文")
    return [normalize_repeats(x) for x in batch]


# =========================
# 主翻译函数（并发）
# =========================

def translate(
    texts,
    src,
    tgt,
    model,
    config,
    style_prompt,
    batch_size,
    temperature,
    progress_cb=None
):
    total = len(texts)

    # 🔴 并发控制（4070Ti 推荐 2~3）
    max_workers = min(3, config.get("max_workers", 2))

    # 切 batch
    batches = []
    for i in range(0, total, batch_size):
        batches.append((i, texts[i:i+batch_size]))

    results = [None] * len(batches)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {}

        for idx, (start_idx, batch) in enumerate(batches):
            future = executor.submit(
                process_batch,
                batch,
                idx,
                src,
                tgt,
                model,
                config,
                style_prompt,
                temperature
            )
            future_to_index[future] = idx

        completed = 0

        for future in as_completed(future_to_index):
            index = future_to_index[future]

            try:
                results[index] = future.result()
            except Exception as e:
                logger.error(f"[Batch {index}] 崩溃: {e}")
                results[index] = batches[index][1]

            completed += 1

            if progress_cb:
                progress_cb(min(completed * batch_size, total), total)

    # flatten
    final = []
    for r in results:
        final.extend(r)

    # =========================
    # 全局兜底（长度对齐）
    # =========================

    if len(final) != len(texts):
        logger.warning(f"长度异常: {len(final)} vs {len(texts)}")

        if len(final) < len(texts):
            final.extend(texts[len(final):])
        else:
            final = final[:len(texts)]

    # =========================
    # 🔴 最终重复清洗（关键）
    # =========================

    final = [normalize_repeats(x) for x in final]

    logger.info("翻译完成")

    return final