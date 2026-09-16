from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import uuid
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from app.config import settings
from app.cloud.xiangong import XiangongClient
from app.jobs import Job, store
from app.pipeline.caption import apply_caption_review, translate_caption_batch
from app.pipeline.crop import apply_crop_manifest
from app.pipeline.orchestrator import continue_training, run_job, start_model_training
from app.trainers.xiangong import XiangongCloudTrainer


worker_lock = asyncio.Lock()
tasks: set[asyncio.Task] = set()


async def execute_job(job_id: str) -> None:
    # One training process per app instance; never compete for the same GPU.
    async with worker_lock:
        await asyncio.to_thread(run_job, job_id)


async def execute_training(job_id: str) -> None:
    async with worker_lock:
        await asyncio.to_thread(continue_training, job_id)


async def execute_model_training(job_id: str) -> None:
    async with worker_lock:
        await asyncio.to_thread(start_model_training, job_id)


async def execute_cloud_training(job_id: str) -> None:
    async with worker_lock:
        await asyncio.to_thread(start_model_training, job_id, XiangongCloudTrainer())


@asynccontextmanager
async def lifespan(app):
    for path in settings.data_root.glob('*/job.json'):
        job = store.get(path.parent.name)
        if job and job.status in {'queued', 'running', 'queued_training'}:
            store.update(job.id, status='failed', stage='任务中断', message='服务已重启，请重新提交任务')
    yield
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title=settings.app_name, lifespan=lifespan)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.middleware("http")
async def disable_frontend_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "trainer_backend": settings.trainer_backend, "base_model": settings.base_model_id,
            "caption_backend": settings.caption_backend}


@app.get('/api/cloud/status')
def cloud_status() -> dict:
    missing = []
    if not settings.xiangong_api_token.get_secret_value().strip():
        missing.append('XIANGONG_API_TOKEN')
    if not settings.xiangong_instance_id.strip():
        missing.append('XIANGONG_INSTANCE_ID')
    if not settings.xiangong_ssh_key_path.expanduser().is_file():
        missing.append('XIANGONG_SSH_KEY_PATH')
    result = {
        'configured': not missing,
        'missing': missing,
        'instance_id': settings.xiangong_instance_id,
        'auto_release_gpu': settings.cloud_auto_release_gpu,
        'minimum_images': settings.min_cloud_train_images,
    }
    if missing:
        return result
    try:
        with XiangongClient(settings.xiangong_api_token.get_secret_value(), settings.xiangong_api_url) as client:
            instance = client.get_instance(settings.xiangong_instance_id)
            balance = client.balance()
        result.update({
            'reachable': True,
            'instance_status': instance.get('status'),
            'gpu_model': instance.get('gpu_model'),
            'price_per_hour': instance.get('price_per_hour'),
            'balance': balance.get('balance') if isinstance(balance, dict) else None,
        })
    except Exception as exc:
        result.update({'reachable': False, 'error': str(exc)})
    return result


def safe_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", raw.strip()).strip("_")
    return cleaned[:48] or "project"


def safe_trigger(raw: str, project_name: str) -> str:
    value = raw.strip()
    if not value:
        fallback = re.sub(r'[^A-Za-z0-9_-]+', '_', project_name).strip('_').lower()[:24]
        return f'vlf_{fallback or "style"}'
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{1,39}', value):
        raise HTTPException(400, '触发词需以英文字母开头，只能包含字母、数字、下划线或短横线，长度 2–40')
    return value


@app.post("/api/jobs")
async def create_job(
    video: UploadFile | None = File(None),
    images: list[UploadFile] | None = File(None),
    mode: str = Form("auto"),
    project_name: str = Form("project"),
    trigger_word: str = Form(""),
) -> dict:
    if mode not in {"auto", "style", "character"}:
        raise HTTPException(400, "mode 必须是 auto/style/character")
    image_uploads = images or []
    if bool(video) == bool(image_uploads):
        raise HTTPException(400, "请选择一个视频，或选择一组图片")
    source_type = 'video' if video else 'images'
    uploads = [video] if video else image_uploads
    video_suffixes = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    image_suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    suffixes = [Path(item.filename or '').suffix.lower() for item in uploads]
    allowed = video_suffixes if source_type == 'video' else image_suffixes
    if any(suffix not in allowed for suffix in suffixes):
        label = "MP4/MOV/MKV/AVI/WEBM" if source_type == 'video' else "JPG/JPEG/PNG/WEBP/BMP"
        raise HTTPException(400, f"暂只支持 {label}")
    image_limit = settings.max_style_frames if mode in {'auto', 'style'} else settings.max_character_frames
    if source_type == 'images' and len(uploads) > image_limit:
        raise HTTPException(400, f"当前模式最多上传 {image_limit} 张图片")

    job_id = uuid.uuid4().hex[:12]
    name = safe_name(project_name)
    trigger = safe_trigger(trigger_word, name)
    job_dir = store.job_dir(job_id)
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    filename = f"input{suffixes[0]}" if source_type == 'video' else ""
    image_filenames = [f"image_{index:04d}{suffix}" for index, suffix in enumerate(suffixes, 1)]
    stored_names = [filename] if source_type == 'video' else image_filenames
    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    saved: list[Path] = []
    try:
        for upload, stored_name in zip(uploads, stored_names):
            target = input_dir / stored_name
            file_written = 0
            saved.append(target)
            with target.open("wb") as handle:
                while chunk := await upload.read(1024 * 1024):
                    written += len(chunk)
                    file_written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(413, f"上传素材总大小超过 {settings.max_upload_mb} MB")
                    handle.write(chunk)
            if not file_written:
                raise HTTPException(400, f"文件为空：{upload.filename or stored_name}")
        if source_type == 'images':
            (job_dir / 'input_manifest.json').write_text(json.dumps({
                'source_type': 'images',
                'images': [
                    {'original_name': upload.filename, 'stored_name': stored_name}
                    for upload, stored_name in zip(uploads, stored_names)
                ],
            }, ensure_ascii=False, indent=2), encoding='utf8')
    except BaseException:
        for target in saved:
            target.unlink(missing_ok=True)
        raise
    finally:
        for upload in uploads:
            await upload.close()

    job = Job(
        id=job_id,
        mode=mode,
        name=name,
        video_filename=filename,
        trigger=trigger,
        source_type=source_type,
        image_filenames=image_filenames if source_type == 'images' else [],
    )
    store.save(job)
    task = asyncio.create_task(execute_job(job_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return job.__dict__


class CropFrame(BaseModel):
    output: str
    x: int
    y: int
    width: int
    height: int


class CropSubmission(BaseModel):
    images: list[CropFrame]
    deleted: list[str] = Field(default_factory=list)


class CropDraft(BaseModel):
    deleted: list[str] = Field(default_factory=list)


class CaptionFrame(BaseModel):
    image: str
    caption: str


class CaptionSubmission(BaseModel):
    images: list[CaptionFrame]
    trigger: str = ""


class TranslationFrame(BaseModel):
    image: str
    text: str = Field(min_length=1, max_length=1200)


class CaptionTranslationSubmission(BaseModel):
    direction: str
    images: list[TranslationFrame] = Field(min_length=1, max_length=120)
    trigger: str = ""


@app.get('/api/jobs/{job_id}/crops')
def get_crops(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    path = store.job_dir(job_id) / 'crops.json'
    if not path.is_file():
        raise HTTPException(404, '裁切记录不存在')
    manifest = json.loads(path.read_text(encoding='utf8'))
    draft_path = store.job_dir(job_id) / 'crop_draft.json'
    if draft_path.is_file():
        draft = json.loads(draft_path.read_text(encoding='utf8'))
        manifest['deleted'] = draft.get('deleted', [])
    else:
        manifest['deleted'] = []
    return manifest


@app.post('/api/jobs/{job_id}/crops/draft')
def save_crop_draft(job_id: str, draft: CropDraft) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status != 'crop_review':
        raise HTTPException(409, '任务当前不在裁切审核阶段')
    job_dir = store.job_dir(job_id)
    manifest_path = job_dir / 'crops.json'
    if not manifest_path.is_file():
        raise HTTPException(404, '裁切记录不存在')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    existing = {item['output'] for item in manifest.get('images', [])}
    deleted = draft.deleted
    if len(deleted) != len(set(deleted)):
        raise HTTPException(400, '移除列表包含重复图片')
    if not set(deleted).issubset(existing):
        raise HTTPException(400, '移除列表包含未知图片')
    if len(existing) - len(deleted) < 1:
        raise HTTPException(400, '训练集至少保留一张图片')
    draft_path = job_dir / 'crop_draft.json'
    temporary = draft_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'deleted': deleted}, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(draft_path)
    return {'ok': True, 'deleted': deleted}


@app.get('/api/jobs/{job_id}/crop-image/{kind}/{filename}')
def get_crop_image(job_id: str, kind: str, filename: str) -> FileResponse:
    if kind not in {'crop_sources', 'training'} or Path(filename).name != filename:
        raise HTTPException(400, '非法图片路径')
    path = store.job_dir(job_id) / kind / filename
    if not path.is_file():
        raise HTTPException(404, '图片不存在')
    return FileResponse(path, media_type='image/jpeg')


@app.post('/api/jobs/{job_id}/crops')
async def confirm_crops(job_id: str, submission: CropSubmission) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status != 'crop_review':
        raise HTTPException(409, '任务当前不在裁切审核阶段')
    try:
        manifest = apply_crop_manifest(
            store.job_dir(job_id),
            [item.model_dump() for item in submission.images],
            submission.deleted,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    (store.job_dir(job_id) / 'crop_draft.json').unlink(missing_ok=True)
    store.update(
        job_id,
        status='queued_training',
        stage='等待训练',
        progress=68,
        message=f'裁切已确认，保留 {len(manifest["images"])} 张，等待训练',
        stats={'selected_frames': len(manifest['images']), 'manual_removed': len(submission.deleted)},
    )
    task = asyncio.create_task(execute_training(job_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {'ok': True}


@app.get('/api/jobs/{job_id}/captions')
def get_captions(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    path = store.job_dir(job_id) / 'captions.json'
    if not path.is_file():
        raise HTTPException(404, 'Caption 记录不存在')
    payload = json.loads(path.read_text(encoding='utf8'))
    payload['trigger'] = job.trigger or safe_trigger('', job.name)
    return payload


@app.post('/api/jobs/{job_id}/captions/translate')
def translate_captions(job_id: str, submission: CaptionTranslationSubmission) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status != 'caption_review':
        raise HTTPException(409, '任务当前不在 Caption 审核阶段')
    if submission.direction not in {'en_to_zh', 'zh_to_en'}:
        raise HTTPException(400, '翻译方向无效')
    evidence_path = store.job_dir(job_id) / 'captions.json'
    evidence = json.loads(evidence_path.read_text(encoding='utf8'))
    existing = {item['image']: item for item in evidence.get('images', [])}
    requested = [item.model_dump() for item in submission.images]
    names = [item['image'] for item in requested]
    if len(set(names)) != len(names):
        raise HTTPException(400, '翻译列表包含重复图片')
    if not set(names).issubset(existing):
        raise HTTPException(400, '翻译列表包含未知图片')
    trigger = safe_trigger(submission.trigger, job.name)
    try:
        translated = translate_caption_batch(requested, submission.direction, job.mode, trigger)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(502, str(exc)) from exc
    requested_by_image = {item['image']: item['text'] for item in requested}
    for item in translated:
        image = item['image']
        if submission.direction == 'en_to_zh':
            existing[image]['caption_zh'] = item['text']
        else:
            existing[image]['caption_zh'] = requested_by_image[image]
            existing[image]['caption'] = item['text']
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf8')
    return {'images': translated}


@app.post('/api/jobs/{job_id}/captions')
async def confirm_captions(job_id: str, submission: CaptionSubmission) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status != 'caption_review':
        raise HTTPException(409, '任务当前不在 Caption 审核阶段')
    trigger = safe_trigger(submission.trigger, job.name)
    try:
        old_trigger = job.trigger or safe_trigger('', job.name)
        normalized_images = []
        for item in submission.images:
            caption = re.sub(rf'^\s*{re.escape(old_trigger)}\s*[,;:.\-]?\s*', '', item.caption, flags=re.IGNORECASE)
            normalized_images.append({'image': item.image, 'caption': caption})
        apply_caption_review(
            store.job_dir(job_id) / 'metadata.csv',
            store.job_dir(job_id),
            normalized_images,
            trigger,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    store.update(job_id, trigger=trigger, status='queued_training', stage='等待训练', progress=74, message='Caption 已确认，等待训练')
    task = asyncio.create_task(execute_model_training(job_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {'ok': True}


@app.post('/api/jobs/{job_id}/cloud-train')
async def start_cloud_train(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    retryable_cloud_failure = (
        job.status == 'failed'
        and (store.job_dir(job_id) / 'cloud-lifecycle.json').is_file()
    )
    if job.status != 'dryrun_done' and not retryable_cloud_failure:
        raise HTTPException(409, '只有完成数据集审核的任务可以提交云训练')
    if job.stats.get('caption_backend') == 'template':
        raise HTTPException(409, '模板 Caption 不能用于正式云训练，请用视觉模型重新生成数据集')
    frames = int(job.stats.get('selected_frames') or 0)
    if frames < settings.min_cloud_train_images:
        raise HTTPException(409, f'训练图片不足：当前 {frames} 张，至少需要 {settings.min_cloud_train_images} 张')
    try:
        XiangongCloudTrainer.validate_configuration()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    store.update(job_id, status='queued_training', stage='等待云训练', progress=75,
                 message='已提交仙宫云训练，准备启动 GPU')
    task = asyncio.create_task(execute_cloud_training(job_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {'ok': True}


@app.get("/api/jobs/{job_id}/download")
def download_result(job_id: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    if job.status not in {'completed', 'dryrun_done', 'review_required'}:
        raise HTTPException(409, "任务尚未完成，不能下载部分结果")
    root = store.job_dir(job_id)
    # Unique archives prevent concurrent downloads from overwriting one another.
    with tempfile.NamedTemporaryFile(suffix='.zip', dir=root, delete=False) as f:
        archive = Path(f.name)
    try:
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for name in ('final', 'training', 'crop_sources', 'subtitle_masks', 'repairs', 'metadata.csv', 'captions.json', 'caption-cache.json', 'job.json', 'config.json',
                         'selection.json', 'crops.json', 'scenes.json', 'training.log', 'failure.log',
                         'command.json', 'preflight.json', 'preflight-stage1.json', 'preflight-stage2.json',
                         'train-help.txt', 'official-Qwen-Image-2512.sh', 'resources.json',
                         'preprocess.log', 'resources-preprocess.json', 'resources-training.json'):
                item = root / name
                for path in sorted(item.rglob('*')) if item.is_dir() else [item]:
                    if path.is_file() and not path.is_symlink():
                        z.write(path, path.relative_to(root).as_posix())
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return FileResponse(archive, filename=f'{job.name}_result.zip',
                        background=BackgroundTask(archive.unlink, missing_ok=True))


@app.get('/api/jobs/{job_id}/dataset')
def download_dataset(job_id: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status not in {'completed', 'dryrun_done', 'review_required'}:
        raise HTTPException(409, '任务尚未完成，不能下载部分结果')
    root = store.job_dir(job_id).resolve()
    metadata_path = root / 'metadata.csv'
    if not metadata_path.is_file():
        raise HTTPException(404, '训练数据 metadata.csv 不存在')
    rows = list(csv.DictReader(metadata_path.open(encoding='utf8', newline='')))
    if not rows:
        raise HTTPException(409, '训练数据为空')

    with tempfile.NamedTemporaryFile(suffix='.zip', dir=root, delete=False) as handle:
        archive = Path(handle.name)
    try:
        exported_rows = []
        jsonl = []
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for index, row in enumerate(rows, 1):
                relative = Path(row.get('image', ''))
                source = (root / relative).resolve()
                training_root = (root / 'training').resolve()
                if not source.is_relative_to(training_root) or not source.is_file() or source.is_symlink():
                    raise ValueError(f'训练图片路径无效: {relative.as_posix()}')
                stem = f'{index:04d}'
                image_name = f'images/{stem}{source.suffix.lower()}'
                caption = row.get('caption') or row.get('prompt') or ''
                prompt = row.get('prompt') or caption
                bundle.write(source, image_name)
                bundle.writestr(f'images/{stem}.txt', caption.encode('utf8'))
                exported_rows.append({'image': image_name, 'caption': caption, 'prompt': prompt})
                jsonl.append(json.dumps({'file_name': image_name, 'text': prompt}, ensure_ascii=False))

            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=['image', 'caption', 'prompt'])
            writer.writeheader()
            writer.writerows(exported_rows)
            bundle.writestr('metadata.csv', stream.getvalue().encode('utf-8-sig'))
            bundle.writestr('metadata.jsonl', ('\n'.join(jsonl) + '\n').encode('utf8'))
            manifest = {
                'schema_version': 1,
                'project_name': job.name,
                'mode': job.mode,
                'image_count': len(exported_rows),
                'resolution': job.stats.get('crop_size'),
                'base_model': settings.base_model_id,
                'trigger': f"vlf_{job.name.lower().replace(' ', '_')[:24]}",
                'caption_backend': job.stats.get('caption_backend'),
                'caption_reviewed': True,
                'source_job_id': job.id,
            }
            bundle.writestr('dataset_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf8'))
            bundle.writestr('README.txt', (
                '标准训练数据集\n\n'
                'images/：连续编号的训练图片；同名 .txt 为常见 LoRA 训练器使用的 Caption。\n'
                'metadata.csv：DiffSynth/Qwen-Image 使用，路径相对于本压缩包根目录。\n'
                'metadata.jsonl：兼容 Hugging Face ImageFolder 的 file_name/text 格式。\n'
                'dataset_manifest.json：数据集来源、模型、分辨率和打标后端。\n'
            ).encode('utf8'))
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    return FileResponse(archive, filename=f'{job.name}_dataset.zip',
                        background=BackgroundTask(archive.unlink, missing_ok=True))


@app.get('/api/jobs/{job_id}/lora')
def download_lora(job_id: str) -> FileResponse:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, '任务不存在')
    if job.status != 'completed':
        raise HTTPException(409, '尚未生成真实 LoRA')
    path = Path(job.outputs.get('result', '')).resolve()
    root = (store.job_dir(job_id) / 'final').resolve()
    if not path.is_relative_to(root) or path.suffix != '.safetensors' or not path.is_file():
        raise HTTPException(404, 'LoRA 文件不存在')
    return FileResponse(path, filename=path.name, media_type='application/octet-stream')
