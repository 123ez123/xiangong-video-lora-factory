const $ = (id) => document.getElementById(id);
const form = $("jobForm");
const media = $("media");
const dropzone = $("dropzone");
const submitBtn = $("submitBtn");
let timer = null;
let cropSession = null;
let cropJobId = null;
let cropIndex = 0;
let cropImage = null;
let dragPoint = null;
let captionSession = null;
let captionJobId = null;
let activeJobCreatedAt = null;
let lastCloudStatusAt = 0;
let cloudStatusLoading = false;

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {...options, signal: controller.signal});
  } finally {
    clearTimeout(timeout);
  }
}

async function updateCloudStatus(force = false) {
  const now = Date.now();
  if (cloudStatusLoading || (!force && now - lastCloudStatusAt < 10000)) return;
  cloudStatusLoading = true;
  lastCloudStatusAt = now;
  try {
    const response = await fetchWithTimeout('/api/cloud/status', {}, 20000);
    const cloud = await response.json();
    if (!response.ok || cloud.reachable === false) throw new Error(cloud.error || '暂时无法连接');
    const balance = Number.isFinite(Number(cloud.balance)) ? `余额 ¥${Number(cloud.balance).toFixed(2)}` : '余额未知';
    const price = Number.isFinite(Number(cloud.price_per_hour)) ? `¥${Number(cloud.price_per_hour).toFixed(2)}/小时` : '单价未知';
    const status = cloud.instance_status || '状态未知';
    $("cloudLive").textContent = `仙宫云：${balance} · ${price} · 实例 ${status}`;
  } catch (error) {
    $("cloudLive").textContent = `仙宫云：${error.message}`;
  } finally {
    cloudStatusLoading = false;
  }
}

const stageOrder = [
  '分析视频', '抽取候选帧', '检查训练图片', '生成图片描述', '检查图片描述',
  '启动云 GPU', '等待 SSH', '准备云环境', '上传训练数据', '云端训练 LoRA',
  '下载训练结果', '释放云 GPU'
];

function formatDuration(seconds) {
  const value = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const secs = value % 60;
  return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}` : `${minutes}:${String(secs).padStart(2, '0')}`;
}

function formatAge(seconds) {
  if (seconds < 60) return `${seconds} 秒前`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟前`;
  return `${Math.floor(seconds / 3600)} 小时前`;
}

function resolveStage(job) {
  const aliases = {
    '整理训练集': '抽取候选帧', '同步训练程序': '准备云环境', '校验训练环境': '准备云环境',
    '缓存训练特征': '云端训练 LoRA', '训练 LoRA': '云端训练 LoRA', '校验训练产物': '下载训练结果',
    '准备训练': '上传训练数据'
  };
  const reportedStage = job.status === 'failed' && job.stats?.failed_stage ? job.stats.failed_stage : job.stage;
  const direct = stageOrder.find(stage => (reportedStage || '').includes(stage));
  if (direct) return direct;
  const alias = Object.entries(aliases).find(([source]) => (reportedStage || '').includes(source));
  if (alias) return alias[1];
  const progress = Number(job.progress || 0);
  if (progress < 20) return '分析视频';
  if (progress < 65) return '抽取候选帧';
  if (progress < 69) return '检查训练图片';
  if (progress < 72) return '生成图片描述';
  if (progress < 75) return '检查图片描述';
  if (progress < 77) return '启动云 GPU';
  if (progress < 79) return '等待 SSH';
  if (progress < 80) return '准备云环境';
  if (progress < 82) return '上传训练数据';
  if (progress < 96) return '云端训练 LoRA';
  if (progress < 99) return '下载训练结果';
  return '释放云 GPU';
}

function updateStagePanel(job) {
  activeJobCreatedAt = activeJobCreatedAt || job.created_at;
  const current = resolveStage(job);
  const index = stageOrder.indexOf(current);
  const completed = job.status === 'completed';
  const localDone = job.status === 'dryrun_done';
  document.querySelectorAll('.stage-item').forEach((item, i) => {
    const done = completed || (localDone && i <= 4) || (index >= 0 && i < index);
    item.classList.toggle('done', done);
    item.classList.toggle('active', !completed && !localDone && index >= 0 && i === index);
    item.classList.toggle('failed', job.status === 'failed' && i === Math.max(index, 0));
  });
  const elapsed = activeJobCreatedAt ? Math.max(0, Math.round((Date.now() - Date.parse(activeJobCreatedAt)) / 1000)) : 0;
  const updatedAgo = job.updated_at ? Math.max(0, Math.round((Date.now() - Date.parse(job.updated_at)) / 1000)) : 0;
  $("elapsedLabel").textContent = `任务耗时 ${formatDuration(elapsed)}`;
  $("updateLabel").textContent = updatedAgo < 5 ? '刚刚更新' : `最近更新 ${formatAge(updatedAgo)}`;
  $("liveDetail").textContent = job.message || '等待状态更新';
  $("liveDetail").classList.toggle('waiting', !['completed', 'dryrun_done', 'failed', 'review_required'].includes(job.status));
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    $("health").textContent = `${d.base_model} · ${d.trainer_backend} · Caption ${d.caption_backend}`;
  } catch {
    $("health").textContent = '服务未连接';
  }
}
checkHealth();

["dragenter", "dragover"].forEach(evt => dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add('drag'); }));
["dragleave", "drop"].forEach(evt => dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove('drag'); }));
dropzone.addEventListener('drop', e => {
  if (e.dataTransfer.files.length) {
    media.files = e.dataTransfer.files;
    reflectFiles();
  }
});
media.addEventListener('change', reflectFiles);
function isImageFile(file) { return file.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp)$/i.test(file.name); }
function isVideoFile(file) { return file.type.startsWith('video/') || /\.(mp4|mov|mkv|avi|webm)$/i.test(file.name); }
function reflectFiles(){
  const files = [...media.files];
  if(!files.length) return;
  const images = files.every(isImageFile);
  const oneVideo = files.length === 1 && isVideoFile(files[0]);
  const totalMb = files.reduce((sum, file) => sum + file.size, 0) / 1024 / 1024;
  $("dropTitle").textContent = images ? `已选择 ${files.length} 张图片` : oneVideo ? files[0].name : '素材类型不一致';
  $("dropMeta").textContent = `${totalMb.toFixed(1)} MB · ${images ? '将直接进入裁切和打标' : oneVideo ? '将自动分析镜头并选帧' : '请选择一个视频，或只选择图片'} · 点击可更换`;
  const raw = files[0].name.replace(/\.[^.]+$/, '').replace(/[^\w\u4e00-\u9fff-]+/g, '_');
  if ($("projectName").value === 'project') $("projectName").value = raw.slice(0, 40) || 'project';
}

document.querySelectorAll('input[name="mode"]').forEach(el => el.addEventListener('change', () => {
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const hints = {
    auto: '自动模式：V1 先按风格数据集流程运行，后续接角色聚类。',
    style: '风格模式：增加场景/景别变化，避免单一角色占比过高。',
    character: '人物模式：V1 会先完成预处理，但在角色聚类接入前会停在审核阶段。'
  };
  $("modeHint").textContent = hints[mode];
}));

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  $("formError").textContent = '';
  const files = [...media.files];
  if (!files.length) { $("formError").textContent = '请先选择一个视频或一组图片。'; return; }
  const images = files.every(isImageFile);
  const oneVideo = files.length === 1 && isVideoFile(files[0]);
  if (!images && !oneVideo) { $("formError").textContent = '不能混合上传图片和视频；视频一次只能选择一个。'; return; }
  submitBtn.disabled = true;
  submitBtn.textContent = '正在上传 0%';
  $("uploadFeedback").classList.remove('hidden');
  $("uploadBar").style.width = '0%';
  $("uploadPercent").textContent = '0%';
  const fd = new FormData(form);
  if (oneVideo) fd.set('video', files[0]);
  else files.forEach(file => fd.append('images', file));
  const uploadStarted = Date.now();
  const uploadClock = setInterval(() => {
    $("uploadDetail").textContent = `已用时 ${formatDuration((Date.now() - uploadStarted) / 1000)} · 正在上传到本机，请保持页面打开`;
  }, 1000);
  try {
    const d = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/jobs');
      xhr.upload.addEventListener('progress', event => {
        if (!event.lengthComputable) return;
        const percent = Math.min(100, Math.round(event.loaded / event.total * 100));
        submitBtn.textContent = `正在上传 ${percent}%`;
        $("uploadPercent").textContent = `${percent}%`;
        $("uploadBar").style.width = `${percent}%`;
        $("uploadLabel").textContent = percent === 100 ? '上传完成，正在创建任务' : '正在上传到本机';
      });
      xhr.addEventListener('load', () => {
        let payload = {};
        try { payload = JSON.parse(xhr.responseText || '{}'); } catch {}
        if (xhr.status < 200 || xhr.status >= 300) reject(new Error(payload.detail || '创建任务失败'));
        else resolve(payload);
      });
      xhr.addEventListener('error', () => reject(new Error('上传连接中断，请检查本地服务后重试')));
      xhr.send(fd);
    });
    $("createView").classList.add('hidden');
    $("progressView").classList.remove('hidden');
    localStorage.setItem('activeJob', d.job_id);
    poll(d.job_id);
  } catch(err){
    $("formError").textContent = err.message;
    submitBtn.disabled = false;
    submitBtn.textContent = '开始处理';
    $("uploadFeedback").classList.add('hidden');
  } finally {
    clearInterval(uploadClock);
  }
});

async function poll(jobId){
  clearTimeout(timer);
  try {
    const r = await fetch(`/api/jobs/${jobId}`);
    if (!r.ok) throw new Error(r.status === 404 ? '任务不存在' : '进度连接失败');
    const j = await r.json();
    updateStagePanel(j);
    updateCloudStatus();
    $("jobTitle").textContent = j.stage || '处理中';
    $("jobMessage").textContent = j.message || '';
    $("percent").textContent = `${j.progress || 0}%`;
    $("progressBar").style.width = `${j.progress || 0}%`;
    $("progressTrack").setAttribute('aria-valuenow', String(j.progress || 0));
    const imageSource = j.source_type === 'images';
    $("sourceStageLabel").textContent = imageSource ? '导入图片' : '分析视频';
    $("selectionStageLabel").textContent = imageSource ? '整理训练图片' : '提取与筛选画面';
    $("sceneLabel").textContent = imageSource ? '上传图片' : '镜头';
    $("frameLabel").textContent = imageSource ? '训练图片' : '训练帧';
    $("sceneCount").textContent = imageSource ? (j.stats?.uploaded_images ?? j.image_filenames?.length ?? '—') : (j.stats?.scenes ?? '—');
    $("frameCount").textContent = j.stats?.selected_frames ?? '—';
    $("subtitleCount").textContent = j.stats?.subtitle_flagged ?? '—';
    $("jobDetails").textContent = JSON.stringify({stats:j.stats, outputs:j.outputs, error:j.error}, null, 2);
    const terminal = ['completed','dryrun_done','failed','review_required'].includes(j.status);
    $("progressBar").classList.toggle('running', !terminal && !['crop_review','caption_review'].includes(j.status));
    if (j.status === 'crop_review') {
      $("cropReview").classList.remove('hidden');
      $("captionReview").classList.add('hidden');
      $("resultCard").classList.add('hidden');
      $("newJob").classList.remove('hidden');
      await loadCropReview(jobId);
      return;
    }
    $("cropReview").classList.add('hidden');
    if (j.status === 'caption_review') {
      $("captionReview").classList.remove('hidden');
      $("resultCard").classList.add('hidden');
      $("newJob").classList.remove('hidden');
      await loadCaptionReview(jobId);
      return;
    }
    $("captionReview").classList.add('hidden');
    if (terminal) {
      $("newJob").classList.remove('hidden');
      $("resultCard").classList.remove('hidden');
      if (j.status === 'failed') {
        $("resultTitle").textContent = '任务失败';
        $("resultText").textContent = j.message;
        $("downloadBtn").classList.add('hidden');
        // Keep a cloud resource failure retryable without rebuilding the
        // dataset. The server checks for the cloud lifecycle record before it
        // accepts this retry path.
        const cloudRetryable = j.message?.includes('GPU') || j.message?.includes('云');
        if (cloudRetryable) {
          const cloud = await fetchWithTimeout('/api/cloud/status', {}, 20000).then(r => r.json());
          const button = $("cloudTrainBtn");
          button.dataset.jobId = jobId;
          button.dataset.price = cloud.price_per_hour ?? '';
          button.dataset.balance = cloud.balance ?? '';
          button.disabled = !cloud.configured || cloud.reachable === false;
          button.textContent = cloud.configured ? '重新提交仙宫云训练' : `云训练尚未配置：${cloud.missing.join('、')}`;
          button.classList.remove('hidden');
        } else {
          $("cloudTrainBtn").disabled = false;
          $("cloudTrainBtn").classList.add('hidden');
        }
      } else {
        $("bundleBtn").href = `/api/jobs/${jobId}/download`;
        $("bundleBtn").classList.remove('hidden');
        $("resultTitle").textContent = j.status === 'completed' ? 'LoRA 已生成 · 待评测' : j.status === 'review_required' ? '人物数据集待审核' : '预处理已完成';
        const templateData = j.stats?.caption_backend === 'template';
        $("resultText").textContent = j.status === 'completed'
          ? '下载最新 checkpoint；尚未进行质量推荐。'
          : j.status === 'dryrun_done'
            ? templateData
              ? '测试流程已完成：未执行 GPU 训练，Caption 为模板占位，不可作为正式训练数据。'
              : '数据集已完成：未执行 GPU 训练，可下载后交给兼容训练器。'
            : '角色识别尚未接入，未开始人物训练。';
        $("downloadBtn").textContent = j.status === 'completed' ? '下载 LoRA' : '下载标准数据集';
        $("downloadBtn").href = `/api/jobs/${jobId}/${j.status === 'completed' ? 'lora' : 'dataset'}`;
        $("cloudTrainBtn").classList.add('hidden');
        if (j.status === 'dryrun_done' && !templateData && Number(j.stats?.selected_frames || 0) >= 10) {
          const cloud = await fetchWithTimeout('/api/cloud/status', {}, 20000).then(r => r.json());
          const button = $("cloudTrainBtn");
          button.dataset.jobId = jobId;
          button.dataset.price = cloud.price_per_hour ?? '';
          button.dataset.balance = cloud.balance ?? '';
          button.disabled = !cloud.configured || cloud.reachable === false;
          button.textContent = cloud.configured
            ? '开始仙宫云训练（会产生费用）'
            : `云训练尚未配置：${cloud.missing.join('、')}`;
          button.classList.remove('hidden');
        }
      }
      return;
    }
  } catch (err) {
    $("jobMessage").textContent = `${err.message}，正在重试…`;
    $("newJob").classList.remove('hidden');
  }
  timer = setTimeout(() => poll(jobId), 1500);
}

async function loadCropReview(jobId) {
  if (cropSession && cropJobId === jobId) return;
  const r = await fetch(`/api/jobs/${jobId}/crops`);
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || '无法读取裁切图片');
  data.images.forEach(frame => frame.initial = {x:frame.x, y:frame.y, width:frame.width, height:frame.height});
  const allImages = data.images;
  const deleted = Array.isArray(data.deleted) ? data.deleted : [];
  const deletedSet = new Set(deleted);
  data.removed = allImages.map((frame, index) => ({frame, index})).filter(({frame}) => deletedSet.has(frame.output));
  data.images = allImages.filter(frame => !deletedSet.has(frame.output));
  data.deleted = data.removed.map(({frame}) => frame.output);
  cropSession = data;
  cropJobId = jobId;
  cropIndex = 0;
  buildCropStrip();
  await showCrop(0);
}

async function saveCropDeletionDraft() {
  const r = await fetch(`/api/jobs/${cropJobId}/crops/draft`, {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({deleted: cropSession.deleted}),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || '保存移除状态失败');
}

function cropUrl(frame, source=true) {
  const path = source ? frame.source : frame.output;
  const bits = path.split('/');
  return `/api/jobs/${cropJobId}/crop-image/${bits[0]}/${encodeURIComponent(bits.at(-1))}`;
}

function buildCropStrip() {
  const strip = $("cropStrip");
  strip.replaceChildren();
  cropSession.images.forEach((frame, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'crop-thumb';
    button.setAttribute('aria-label', `第 ${index + 1} 张`);
    const img = document.createElement('img');
    img.src = cropUrl(frame, false);
    img.alt = '';
    button.appendChild(img);
    button.addEventListener('click', () => showCrop(index));
    strip.appendChild(button);
  });
}

async function showCrop(index) {
  if (!cropSession) return;
  cropIndex = (index + cropSession.images.length) % cropSession.images.length;
  const frame = cropSession.images[cropIndex];
  cropImage = new Image();
  cropImage.src = cropUrl(frame, true);
  await cropImage.decode();
  const canvas = $("cropCanvas");
  canvas.width = Math.min(cropSession.target_width, 900);
  canvas.height = Math.round(canvas.width * cropSession.target_height / cropSession.target_width);
  $("cropCounter").textContent = `${cropIndex + 1} / ${cropSession.images.length}${cropSession.deleted.length ? ` · 已移除 ${cropSession.deleted.length}` : ''}`;
  $("cropUndoDelete").disabled = cropSession.removed.length === 0;
  document.querySelectorAll('.crop-thumb').forEach((el, i) => el.classList.toggle('active', i === cropIndex));
  document.querySelectorAll('.crop-thumb')[cropIndex]?.scrollIntoView({block:'nearest', inline:'nearest'});
  reflectZoom();
  drawCrop();
}

function drawCrop() {
  if (!cropImage || !cropSession) return;
  const frame = cropSession.images[cropIndex];
  const canvas = $("cropCanvas");
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(cropImage, frame.x, frame.y, frame.width, frame.height, 0, 0, canvas.width, canvas.height);
}

function reflectZoom() {
  if (!cropSession) return;
  const frame = cropSession.images[cropIndex];
  $("cropZoom").value = Math.max(100, Math.min(300, Math.round(frame.initial.width / frame.width * 100)));
}

function clampCrop(frame) {
  frame.width = Math.max(32, Math.min(frame.width, frame.source_width));
  frame.height = frame.width * cropSession.target_height / cropSession.target_width;
  if (frame.height > frame.source_height) {
    frame.height = frame.source_height;
    frame.width = frame.height * cropSession.target_width / cropSession.target_height;
  }
  frame.x = Math.max(0, Math.min(frame.x, frame.source_width - frame.width));
  frame.y = Math.max(0, Math.min(frame.y, frame.source_height - frame.height));
}

const cropCanvas = $("cropCanvas");
cropCanvas.addEventListener('pointerdown', e => {
  if (!cropSession) return;
  dragPoint = {x:e.clientX, y:e.clientY};
  cropCanvas.setPointerCapture(e.pointerId);
  cropCanvas.classList.add('dragging');
});
cropCanvas.addEventListener('pointermove', e => {
  if (!dragPoint || !cropSession) return;
  const frame = cropSession.images[cropIndex];
  const rect = cropCanvas.getBoundingClientRect();
  frame.x -= (e.clientX - dragPoint.x) * frame.width / rect.width;
  frame.y -= (e.clientY - dragPoint.y) * frame.height / rect.height;
  dragPoint = {x:e.clientX, y:e.clientY};
  clampCrop(frame);
  drawCrop();
});
['pointerup','pointercancel'].forEach(type => cropCanvas.addEventListener(type, () => {
  dragPoint = null;
  cropCanvas.classList.remove('dragging');
}));
cropCanvas.addEventListener('wheel', e => {
  if (!cropSession) return;
  e.preventDefault();
  const frame = cropSession.images[cropIndex];
  const oldW = frame.width, oldH = frame.height;
  const factor = e.deltaY > 0 ? 1.08 : 0.92;
  frame.width *= factor;
  frame.height = frame.width * cropSession.target_height / cropSession.target_width;
  frame.x -= (frame.width - oldW) / 2;
  frame.y -= (frame.height - oldH) / 2;
  clampCrop(frame);
  reflectZoom();
  drawCrop();
}, {passive:false});

$("cropZoom").addEventListener('input', e => {
  if (!cropSession) return;
  const frame = cropSession.images[cropIndex];
  const centreX = frame.x + frame.width / 2;
  const centreY = frame.y + frame.height / 2;
  frame.width = frame.initial.width * 100 / Number(e.target.value);
  frame.height = frame.width * cropSession.target_height / cropSession.target_width;
  frame.x = centreX - frame.width / 2;
  frame.y = centreY - frame.height / 2;
  clampCrop(frame);
  drawCrop();
});

$("cropPrev").addEventListener('click', () => showCrop(cropIndex - 1));
$("cropNext").addEventListener('click', () => showCrop(cropIndex + 1));
$("cropReset").addEventListener('click', () => {
  const frame = cropSession.images[cropIndex];
  Object.assign(frame, frame.initial);
  reflectZoom();
  drawCrop();
});
$("cropDelete").addEventListener('click', async () => {
  $("cropError").textContent = '';
  if (!cropSession || cropSession.images.length <= 1) {
    $("cropError").textContent = '训练集至少保留一张图片。';
    return;
  }
  const index = cropIndex;
  const [frame] = cropSession.images.splice(index, 1);
  cropSession.deleted.push(frame.output);
  cropSession.removed.push({frame, index});
  $("cropDelete").disabled = true;
  try {
    await saveCropDeletionDraft();
    cropIndex = Math.min(index, cropSession.images.length - 1);
    buildCropStrip();
    await showCrop(cropIndex);
  } catch (err) {
    cropSession.removed.pop();
    cropSession.deleted.pop();
    cropSession.images.splice(index, 0, frame);
    $("cropError").textContent = err.message;
  } finally {
    $("cropDelete").disabled = false;
  }
});
$("cropUndoDelete").addEventListener('click', async () => {
  $("cropError").textContent = '';
  if (!cropSession?.removed.length) return;
  const {frame, index} = cropSession.removed.pop();
  const insertAt = Math.min(index, cropSession.images.length);
  cropSession.images.splice(insertAt, 0, frame);
  cropSession.deleted = cropSession.deleted.filter(output => output !== frame.output);
  $("cropUndoDelete").disabled = true;
  try {
    await saveCropDeletionDraft();
    buildCropStrip();
    await showCrop(insertAt);
  } catch (err) {
    cropSession.images.splice(insertAt, 1);
    cropSession.deleted.push(frame.output);
    cropSession.removed.push({frame, index});
    $("cropError").textContent = err.message;
    $("cropUndoDelete").disabled = false;
  }
});
$("cropConfirm").addEventListener('click', async () => {
  $("cropError").textContent = '';
  const button = $("cropConfirm");
  button.disabled = true;
  button.textContent = '正在保存…';
  const images = cropSession.images.map(({output,x,y,width,height}) => ({
    output, x:Math.round(x), y:Math.round(y), width:Math.round(width), height:Math.round(height)
  }));
  try {
    const r = await fetch(`/api/jobs/${cropJobId}/crops`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({images, deleted:cropSession.deleted})});
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || '保存裁切失败');
    cropSession = null;
    $("cropReview").classList.add('hidden');
    poll(cropJobId);
  } catch (err) {
    $("cropError").textContent = err.message;
    button.disabled = false;
    button.textContent = '确认裁切并继续训练';
  }
});

async function loadCaptionReview(jobId) {
  if (captionSession && captionJobId === jobId) return;
  const r = await fetch(`/api/jobs/${jobId}/captions`);
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || '无法读取图片描述');
  captionSession = data;
  captionJobId = jobId;
  $("captionTrigger").value = data.trigger || 'vlf_style';
  $("captionCounter").textContent = data.review_flagged ? `${data.images.length} 条 · ${data.review_flagged} 条需检查` : `${data.images.length} 条`;
  const list = $("captionList");
  list.replaceChildren();
  data.images.forEach((item, index) => {
    const card = document.createElement('div');
    card.className = 'caption-item';
    const img = document.createElement('img');
    const filename = item.image.split('/').at(-1);
    img.src = `/api/jobs/${jobId}/crop-image/training/${encodeURIComponent(filename)}`;
    img.alt = `第 ${index + 1} 张训练图片`;
    const fields = document.createElement('div');
    fields.className = 'caption-fields';
    const meta = document.createElement('span');
    meta.className = 'caption-meta';
    const score = document.createElement('span');
    score.className = `caption-score${item.review_required ? ' flagged' : ''}`;
    score.textContent = `质量 ${item.quality_score ?? '—'}`;
    const issues = document.createElement('span');
    issues.className = 'caption-issues';
    issues.textContent = item.quality_issues?.join('；') || `第 ${index + 1} 张 Caption`;
    meta.append(score, issues);
    const englishLabel = document.createElement('label');
    englishLabel.className = 'caption-field';
    const englishTitle = document.createElement('span');
    englishTitle.textContent = '英文训练词';
    const textarea = document.createElement('textarea');
    textarea.className = 'caption-en';
    textarea.value = item.caption;
    textarea.dataset.image = item.image;
    textarea.setAttribute('aria-label', `第 ${index + 1} 张英文训练词`);
    englishLabel.append(englishTitle, textarea);

    const chineseLabel = document.createElement('label');
    chineseLabel.className = 'caption-field';
    const chineseTitle = document.createElement('span');
    chineseTitle.textContent = '中文释义（可修改）';
    const chinese = document.createElement('textarea');
    chinese.className = 'caption-zh';
    chinese.value = item.caption_zh || '';
    chinese.placeholder = '正在生成中文释义…';
    chinese.dataset.image = item.image;
    chinese.setAttribute('aria-label', `第 ${index + 1} 张中文释义`);
    chinese.addEventListener('input', () => {
      chinese.dataset.dirty = 'true';
      $("captionTranslate").disabled = false;
    });
    chineseLabel.append(chineseTitle, chinese);
    fields.append(meta, englishLabel, chineseLabel);
    card.append(img, fields);
    list.appendChild(card);
  });
  const missing = data.images.filter(item => !item.caption_zh).map(item => ({image:item.image, text:item.caption}));
  if (missing.length) await translateReviewText('en_to_zh', missing);
}

async function translateReviewText(direction, images) {
  const button = $("captionTranslate");
  const previous = button.textContent;
  const trigger = $("captionTrigger").value.trim();
  if (!/^[A-Za-z][A-Za-z0-9_-]{1,39}$/.test(trigger)) {
    $("captionError").textContent = '触发词需以英文字母开头，只能包含字母、数字、下划线或短横线，长度 2–40。';
    return;
  }
  button.disabled = true;
  button.textContent = direction === 'en_to_zh' ? '正在生成中文释义…' : '正在同步英文…';
  $("captionError").textContent = '';
  try {
    const response = await fetchWithTimeout(`/api/jobs/${captionJobId}/captions/translate`, {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({
        direction, images, trigger
      })
    }, 130000);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '翻译失败');
    data.images.forEach(item => {
      const selector = direction === 'en_to_zh' ? '.caption-zh' : '.caption-en';
      const field = [...$("captionList").querySelectorAll(selector)].find(el => el.dataset.image === item.image);
      if (field) field.value = item.text;
      if (direction === 'zh_to_en') {
        const chinese = [...$("captionList").querySelectorAll('.caption-zh')].find(el => el.dataset.image === item.image);
        if (chinese) delete chinese.dataset.dirty;
      }
    });
  } catch (error) {
    $("captionError").textContent = error.name === 'AbortError' ? '翻译超时，请稍后重试' : error.message;
  } finally {
    button.textContent = previous;
    button.disabled = ![...$("captionList").querySelectorAll('.caption-zh')].some(el => el.dataset.dirty === 'true');
  }
}

$("captionTranslate").addEventListener('click', async () => {
  const changed = [...$("captionList").querySelectorAll('.caption-zh')]
    .filter(el => el.dataset.dirty === 'true')
    .map(el => ({image:el.dataset.image, text:el.value.trim()}))
    .filter(item => item.text);
  if (changed.length) await translateReviewText('zh_to_en', changed);
});

$("captionConfirm").addEventListener('click', async () => {
  $("captionError").textContent = '';
  const trigger = $("captionTrigger").value.trim();
  if (!/^[A-Za-z][A-Za-z0-9_-]{1,39}$/.test(trigger)) {
    $("captionError").textContent = '触发词需以英文字母开头，只能包含字母、数字、下划线或短横线，长度 2–40。';
    $("captionTrigger").focus();
    return;
  }
  if ([...$("captionList").querySelectorAll('.caption-zh')].some(el => el.dataset.dirty === 'true')) {
    $("captionError").textContent = '中文有修改，请先点击“同步中文修改到英文”。';
    return;
  }
  const button = $("captionConfirm");
  button.disabled = true;
  button.textContent = '正在保存…';
  const images = [...$("captionList").querySelectorAll('.caption-en')].map(el => ({
    image: el.dataset.image, caption: el.value.trim()
  }));
  try {
    const r = await fetch(`/api/jobs/${captionJobId}/captions`, {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({
        images, trigger
      })
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || '保存 Caption 失败');
    captionSession = null;
    $("captionReview").classList.add('hidden');
    poll(captionJobId);
  } catch (err) {
    $("captionError").textContent = err.message;
    button.disabled = false;
    button.textContent = '确认描述并继续训练';
  }
});

$("cloudTrainBtn").addEventListener('click', async () => {
  const button = $("cloudTrainBtn");
  const price = button.dataset.price ? `约 ¥${button.dataset.price}/小时；` : '';
  const balance = button.dataset.balance ? `余额 ¥${button.dataset.balance}；` : '';
  if (!confirm(`${price}${balance}训练完成或失败后将自动关机释放 GPU。确认开始？`)) return;
  button.disabled = true;
  button.textContent = '正在提交…';
  try {
    const response = await fetchWithTimeout(`/api/jobs/${button.dataset.jobId}/cloud-train`, {method:'POST'}, 20000);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '云训练提交失败');
    $("resultCard").classList.add('hidden');
    poll(button.dataset.jobId);
  } catch (error) {
    button.disabled = false;
    button.textContent = '重新提交仙宫云训练';
    $("jobMessage").textContent = error.name === 'AbortError' ? '提交超时，请检查本地服务后重试' : error.message;
  }
});

$("newJob").addEventListener('click', () => { localStorage.removeItem('activeJob'); location.reload(); });
const activeJob = localStorage.getItem('activeJob');
if (activeJob) {
  $("createView").classList.add('hidden');
  $("progressView").classList.remove('hidden');
  poll(activeJob);
}
