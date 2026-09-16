from __future__ import annotations

import csv
import base64
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image
import httpx

from app.config import settings


class Captioner(Protocol):
    name: str
    model_id: str

    def caption(self, image: Path, mode: str) -> str: ...
    def close(self) -> None: ...


def caption_instruction(mode: str) -> str:
    if mode == 'character':
        return (
            'If the frame contains legible subtitles, credits, a title card, prominent logos, or social-media UI, '
            'return exactly REJECT_TEXT_HEAVY. Otherwise, '
            'Describe the visible character in one natural English sentence for image-model training. '
            'Include pose, expression, camera angle, shot size, clothing, action, lighting, and background. '
            'Use generic identity descriptions, write 25 to 50 English words, and return only the sentence.'
        )
    return (
        'If the frame contains legible subtitles, credits, a title card, prominent logos, or social-media UI, '
        'return exactly REJECT_TEXT_HEAVY. Otherwise, '
        'Describe the visible scene in one natural English sentence for image-model training. '
        'Include subjects, action, setting, shot size, composition, lighting, colors, and materials. '
        'Use generic descriptions, write 25 to 50 English words, and return only the sentence.'
    )


def clean_caption(raw: str, trigger: str) -> str:
    text = re.sub(r'\s+', ' ', raw).strip().strip('"\' ')
    text = re.sub(r'^(caption|description)\s*:\s*', '', text, flags=re.I)
    text = text[:600].rstrip(' ,.;')
    if not text:
        raise ValueError('Caption 模型返回了空内容')
    lowered = text.lower()
    forbidden = ('this image', 'the image shows', 'in the image', 'watermark', 'subtitle', 'caption:', 'art style')
    found = next((phrase for phrase in forbidden if phrase in lowered), None)
    if found:
        raise ValueError(f'Caption 含不应学习的元描述: {found}')
    word_count = len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)?", text))
    if word_count < 12 or word_count > 90:
        raise ValueError(f'Caption 英文词数不合格: {word_count}')
    return f'{trigger}, {text}' if not text.lower().startswith(trigger.lower()) else text


class TemplateCaptioner:
    name = 'template-v1'
    model_id = 'none'

    def caption(self, image: Path, mode: str) -> str:
        if mode == 'character':
            return 'a clearly visible animated character with readable pose, expression, clothing, camera angle, lighting, and surrounding environment'
        return 'an animated scene with clear subjects, action, setting, shot scale, balanced composition, lighting, colours, and visible material details'

    def close(self) -> None:
        return None


class Qwen25VLCaptioner:
    name = 'qwen2.5-vl-7b-instruct'

    def __init__(self) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError('Qwen-VL Caption 依赖未安装，请安装 requirements-caption.txt') from exc
        self.torch = torch
        self.model_id = settings.caption_model_id
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            revision=settings.caption_model_revision,
            min_pixels=settings.caption_min_pixels,
            max_pixels=settings.caption_max_pixels,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            revision=settings.caption_model_revision,
            torch_dtype='auto',
            device_map='auto',
        )

    def caption(self, image: Path, mode: str) -> str:
        picture = Image.open(image).convert('RGB')
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': picture},
            {'type': 'text', 'text': caption_instruction(mode)},
        ]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[picture], padding=True, return_tensors='pt')
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=settings.caption_max_new_tokens, do_sample=False)
        trimmed = [output[len(source):] for source, output in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def close(self) -> None:
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class DeepSeekCaptioner:
    name = 'deepseek-v4.1-flash-api'

    def __init__(self, client: httpx.Client | None = None) -> None:
        if not settings.deepseek_api_key.get_secret_value():
            raise RuntimeError('缺少 DEEPSEEK_API_KEY，不能开始真实图片打标')
        self.api_model = settings.caption_deepseek_model_id
        self.model_id = f'{self.api_model}@{settings.caption_deepseek_cache_revision}'
        self.client = client or httpx.Client(
            base_url=settings.deepseek_base_url.rstrip('/'),
            headers={'Authorization': f'Bearer {settings.deepseek_api_key.get_secret_value()}'},
            timeout=settings.caption_api_timeout_seconds,
        )

    def caption(self, image: Path, mode: str) -> str:
        encoded = base64.b64encode(image.read_bytes()).decode('ascii')
        suffix = image.suffix.lower()
        mime = 'image/png' if suffix == '.png' else 'image/webp' if suffix == '.webp' else 'image/jpeg'
        payload = {
            'model': self.api_model,
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': caption_instruction(mode)},
                {'type': 'image_url', 'image_url': {
                    'url': f'data:{mime};base64,{encoded}',
                    'detail': settings.caption_image_detail,
                }},
            ]}],
            'temperature': 0,
            'max_tokens': settings.caption_max_new_tokens,
        }
        last_error = 'unknown error'
        for attempt in range(3):
            try:
                response = self.client.post('/chat/completions', json=payload)
                response.raise_for_status()
                content = response.json()['choices'][0]['message']['content']
                if isinstance(content, list):
                    content = ' '.join(part.get('text', '') for part in content if isinstance(part, dict))
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('API 返回空 Caption')
                return content
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = f'{type(exc).__name__}: {exc}'
                if attempt < 2:
                    time.sleep(1 << attempt)
        raise RuntimeError(f'DeepSeek Caption API 连续失败 3 次：{last_error}')

    def close(self) -> None:
        self.client.close()


def translate_caption_batch(items: list[dict], direction: str, mode: str, trigger: str,
                            client: httpx.Client | None = None) -> list[dict]:
    """Translate review text in one API call while preserving image identity."""
    if direction not in {'en_to_zh', 'zh_to_en'}:
        raise ValueError('翻译方向无效')
    if not items:
        return []
    api_key = settings.deepseek_api_key.get_secret_value()
    if not api_key:
        raise RuntimeError('缺少 DEEPSEEK_API_KEY，不能生成双语 Caption')
    owns_client = client is None
    api = client or httpx.Client(
        base_url=settings.deepseek_base_url.rstrip('/'),
        headers={'Authorization': f'Bearer {api_key}'},
        timeout=settings.caption_api_timeout_seconds,
    )
    indexed = [{'id': index, 'text': str(item['text'])} for index, item in enumerate(items)]
    if direction == 'en_to_zh':
        instruction = (
            'Translate every English image-training caption into clear Simplified Chinese so a Chinese reviewer can '
            'understand the visual content. Do not translate or repeat the trigger token. Preserve visual facts, shot '
            'size, lighting, colours, actions and materials. Return only JSON in the exact form '
            '{"translations":[{"id":0,"text":"中文"}]} with one item for every input id.'
        )
    else:
        subject = 'character' if mode == 'character' else 'scene'
        instruction = (
            f'Rewrite every Simplified Chinese description as one natural English {subject} caption for image-model '
            'training. Use 25 to 50 English words and preserve all visible facts. Include shot size, composition, '
            'lighting, colours, action and materials when present. Do not add commentary or the trigger token. Return '
            'only JSON in the exact form {"translations":[{"id":0,"text":"English caption"}]} with one item for every input id.'
        )
    payload = {
        'model': settings.caption_deepseek_model_id,
        'messages': [{'role': 'user', 'content': instruction + '\nINPUT:\n' + json.dumps(indexed, ensure_ascii=False)}],
        'temperature': 0,
        'max_tokens': settings.caption_max_new_tokens,
    }
    last_error = 'unknown error'
    try:
        for attempt in range(3):
            try:
                response = api.post('/chat/completions', json=payload)
                response.raise_for_status()
                content = response.json()['choices'][0]['message']['content']
                if isinstance(content, list):
                    content = ' '.join(part.get('text', '') for part in content if isinstance(part, dict))
                if not isinstance(content, str):
                    raise ValueError('翻译 API 返回格式无效')
                start, end = content.find('{'), content.rfind('}')
                if start < 0 or end <= start:
                    raise ValueError('翻译 API 未返回 JSON')
                decoded = json.loads(content[start:end + 1])
                rows = decoded.get('translations')
                if not isinstance(rows, list) or len(rows) != len(items):
                    raise ValueError('翻译结果数量不一致')
                by_id = {int(row['id']): str(row['text']).strip() for row in rows}
                if set(by_id) != set(range(len(items))) or any(not text for text in by_id.values()):
                    raise ValueError('翻译结果缺少条目')
                result = []
                for index, item in enumerate(items):
                    text = by_id[index]
                    if direction == 'zh_to_en':
                        text = clean_caption(text, trigger)
                    result.append({'image': item['image'], 'text': text})
                return result
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = f'{type(exc).__name__}: {exc}'
                if attempt < 2:
                    time.sleep(1 << attempt)
        raise RuntimeError(f'DeepSeek 翻译连续失败 3 次：{last_error}')
    finally:
        if owns_client:
            api.close()


def create_captioner(backend: str | None = None) -> Captioner:
    selected = (backend or settings.caption_backend).lower()
    if selected == 'template':
        return TemplateCaptioner()
    if selected in {'deepseek', 'deepseek-v4.1'}:
        return DeepSeekCaptioner()
    if selected in {'qwen25vl', 'qwen2.5-vl'}:
        return Qwen25VLCaptioner()
    raise ValueError(f'未知 Caption 后端: {selected}')


@dataclass(frozen=True)
class CaptionResult:
    count: int
    generated: int
    cache_hits: int
    review_flagged: int
    rejected_text_heavy: int
    evidence_path: Path


def _key(path: Path, mode: str, model_id: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(f'{digest}|{mode}|{model_id}|caption-v3'.encode()).hexdigest()


REJECT_TEXT_HEAVY = 'REJECT_TEXT_HEAVY'


class CaptionRejected(ValueError):
    pass


def is_text_heavy_answer(raw: str) -> bool:
    normalized = re.sub(r'[^a-z_ ]+', ' ', raw.lower())
    if REJECT_TEXT_HEAVY.lower() in normalized:
        return True
    markers = ('end credits', 'credit text', 'credits list', 'title card', 'social media interface')
    return any(marker in normalized for marker in markers)


def generate_valid_caption(engine: Captioner, image: Path, mode: str, trigger: str) -> str:
    """Retry model answers which arrive successfully but fail the caption contract."""
    last_error: ValueError | None = None
    for _ in range(3):
        raw = engine.caption(image, mode)
        if is_text_heavy_answer(raw):
            raise CaptionRejected('视觉模型判定为字幕、演职员表或文字卡')
        try:
            return clean_caption(raw, trigger)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f'Caption 连续 3 次质量检查失败：{last_error}') from last_error


QUALITY_GROUPS = {
    '景别': ('close-up', 'close up', 'medium shot', 'wide shot', 'full-frame', 'full frame', 'distant', 'foreground'),
    '构图': ('composition', 'centered', 'symmetrical', 'asymmetrical', 'layered', 'depth', 'perspective'),
    '光线': ('light', 'lighting', 'lit', 'shadow', 'sunlight', 'glow', 'backlit'),
    '色彩': ('color', 'colour', 'hue', 'palette', 'blue', 'red', 'green', 'yellow', 'purple', 'warm', 'cool'),
    '材质': ('material', 'texture', 'matte', 'glossy', 'wood', 'stone', 'metal', 'fabric', 'glass'),
    '动作': ('standing', 'sitting', 'walking', 'running', 'holding', 'looking', 'crossing', 'moving', 'floating'),
    '环境': ('background', 'landscape', 'street', 'room', 'forest', 'mountain', 'sky', 'interior', 'exterior', 'scene'),
}


def caption_quality(caption: str) -> tuple[int, list[str]]:
    text = caption.lower()
    words = re.findall(r"[a-z]+(?:[-'][a-z]+)?", text)
    issues = []
    if 20 <= len(words) <= 55:
        score = 35
    elif 12 <= len(words) <= 70:
        score = 25
        issues.append('长度可优化')
    else:
        score = 10
        issues.append('长度异常')
    covered = [name for name, terms in QUALITY_GROUPS.items() if any(term in text for term in terms)]
    score += min(len(covered), 6) * 10
    missing = [name for name in ('景别', '光线', '色彩') if name not in covered]
    if missing:
        issues.append('缺少' + '、'.join(missing))
    return min(score, 100), issues


def annotate_caption_quality(items: list[dict]) -> tuple[list[dict], int]:
    annotated = []
    token_sets = []
    for item in items:
        score, issues = caption_quality(item['caption'])
        tokens = set(re.findall(r'[a-z]{4,}', item['caption'].lower()))
        token_sets.append(tokens)
        annotated.append({**item, 'quality_score': score, 'quality_issues': issues})
    for index, tokens in enumerate(token_sets):
        for other_index in range(index):
            other = token_sets[other_index]
            similarity = len(tokens & other) / max(len(tokens | other), 1)
            if similarity >= 0.82:
                annotated[index]['quality_score'] = max(0, annotated[index]['quality_score'] - 25)
                annotated[index]['quality_issues'].append(f'与第 {other_index + 1} 条过于相似')
                break
    for item in annotated:
        item['review_required'] = item['quality_score'] < 65 or bool(item['quality_issues'])
    return annotated, sum(bool(item['review_required']) for item in annotated)


def caption_dataset(
    metadata_csv: Path,
    job_dir: Path,
    mode: str,
    trigger: str,
    captioner: Captioner | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> CaptionResult:
    engine = captioner or create_captioner()
    cache_path = job_dir / 'caption-cache.json'
    cache = json.loads(cache_path.read_text(encoding='utf8')) if cache_path.is_file() else {}
    rows = list(csv.DictReader(metadata_csv.open(encoding='utf8')))
    generated = 0
    hits = 0
    evidence = []
    accepted_rows = []
    rejected = []
    try:
        for index, row in enumerate(rows, 1):
            image = job_dir / row['image']
            key = _key(image, mode, engine.model_id)
            if key in cache:
                cached = cache[key]
                hits += 1
                if cached == REJECT_TEXT_HEAVY:
                    rejected.append({'image': row['image'], 'reason': 'text_heavy', 'cache_key': key})
                    if progress:
                        progress(index, len(rows))
                    continue
                caption = cached
            else:
                try:
                    caption = generate_valid_caption(engine, image, mode, trigger)
                except CaptionRejected:
                    cache[key] = REJECT_TEXT_HEAVY
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf8')
                    rejected.append({'image': row['image'], 'reason': 'text_heavy', 'cache_key': key})
                    if progress:
                        progress(index, len(rows))
                    continue
                cache[key] = caption
                generated += 1
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf8')
            row['caption'] = caption
            row['prompt'] = caption
            accepted_rows.append(row)
            evidence.append({'image': row['image'], 'caption': caption, 'cache_key': key})
            if progress:
                progress(index, len(rows))
    finally:
        engine.close()

    if not accepted_rows:
        raise ValueError('视觉模型判定全部图片都含字幕、演职员表或文字卡，没有可训练图片')

    temporary = metadata_csv.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image', 'caption', 'prompt'])
        writer.writeheader()
        writer.writerows(accepted_rows)
    temporary.replace(metadata_csv)
    if rejected:
        crop_path = job_dir / 'crops.json'
        if crop_path.is_file():
            crop_data = json.loads(crop_path.read_text(encoding='utf8'))
            rejected_paths = {item['image'] for item in rejected}
            kept_crops = []
            for crop in crop_data.get('images', []):
                if crop.get('output') not in rejected_paths:
                    kept_crops.append(crop)
                    continue
                for relative in (crop.get('output'), crop.get('source')):
                    if not relative:
                        continue
                    source = job_dir / relative
                    if source.is_file():
                        target = job_dir / 'rejected_caption' / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        source.replace(target)
            crop_data['images'] = kept_crops
            crop_path.write_text(json.dumps(crop_data, ensure_ascii=False, indent=2), encoding='utf8')
        (job_dir / 'caption-rejections.json').write_text(
            json.dumps({'count': len(rejected), 'images': rejected}, ensure_ascii=False, indent=2),
            encoding='utf8',
        )
    evidence, review_flagged = annotate_caption_quality(evidence)
    evidence_path = job_dir / 'captions.json'
    evidence_path.write_text(json.dumps({
        'backend': engine.name,
        'model_id': engine.model_id,
        'model_revision': settings.caption_model_revision if engine.name == 'qwen2.5-vl-7b-instruct' else None,
        'mode': mode,
        'review_flagged': review_flagged,
        'rejected_text_heavy': len(rejected),
        'images': evidence,
    }, ensure_ascii=False, indent=2), encoding='utf8')
    return CaptionResult(len(accepted_rows), generated, hits, review_flagged, len(rejected), evidence_path)


def apply_caption_review(metadata_csv: Path, job_dir: Path, submitted: list[dict], trigger: str) -> dict:
    evidence_path = job_dir / 'captions.json'
    evidence = json.loads(evidence_path.read_text(encoding='utf8'))
    existing = {item['image']: item for item in evidence['images']}
    received = {str(item.get('image', '')): item for item in submitted}
    if set(received) != set(existing):
        raise ValueError('必须提交全部图片的 Caption，且每张只能出现一次')

    rows = list(csv.DictReader(metadata_csv.open(encoding='utf8')))
    if {row['image'] for row in rows} != set(existing):
        raise ValueError('Caption 记录与训练数据不一致')
    reviewed = []
    for row in rows:
        caption = clean_caption(str(received[row['image']].get('caption', '')), trigger)
        row['caption'] = caption
        row['prompt'] = caption
        reviewed.append({**existing[row['image']], 'caption': caption, 'reviewed': True})

    temporary = metadata_csv.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image', 'caption', 'prompt'])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(metadata_csv)
    reviewed, review_flagged = annotate_caption_quality(reviewed)
    evidence['images'] = reviewed
    evidence['review_flagged'] = review_flagged
    evidence['review_status'] = 'confirmed'
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf8')
    return evidence
