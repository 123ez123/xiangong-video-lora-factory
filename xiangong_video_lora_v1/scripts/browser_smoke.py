"""Requires pip install playwright && playwright install chromium."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


with sync_playwright() as p:
    browser = p.chromium.launch()
    errors = []
    evidence = Path('artifacts')
    for width, height in [(1280, 900), (390, 844)]:
        context = browser.new_context(viewport={'width': width, 'height': height}, locale='zh-CN', timezone_id='Asia/Shanghai')
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(os.getenv('VLF_BASE_URL', 'http://127.0.0.1:7860'))
        expect(page.get_by_role('button', name='开始处理')).to_be_visible()
        assert not page.locator('details').first.evaluate('(el) => el.open')
        page.keyboard.press('Tab')
        expect(page.locator('#media')).to_be_focused()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=str(evidence / f'home-{width}.png'), full_page=True)
        page.locator('#media').set_input_files(str(evidence/'smoke.mp4'))
        page.get_by_role('radio', name='风格', exact=True).check()
        with page.expect_response(lambda r: r.url.endswith('/api/jobs') and r.request.method == 'POST') as response:
            page.get_by_role('button', name='开始处理').click()
        assert response.value.ok
        job_id = response.value.json()['job_id']
        expect(page.locator('#progressView')).to_be_visible()
        page.reload()
        expect(page.locator('#progressView')).to_be_visible()
        expect(page.get_by_role('heading', name='检查固定比例裁切')).to_be_visible(timeout=120000)
        expect(page.locator('#cropCanvas')).to_be_visible()
        expect(page.get_by_role('slider', name='缩放')).to_be_visible()
        expect(page.locator('.crop-thumb').first).to_be_visible()
        original_crop_count = page.locator('.crop-thumb').count()
        page.screenshot(path=str(evidence/f'crop-review-{width}.png'), full_page=True)
        page.get_by_role('button', name='下一张').click()
        expect(page.locator('#cropCounter')).to_contain_text('2 /')
        page.get_by_role('button', name='恢复自动').click()
        page.get_by_role('button', name='移除当前图').click()
        expect(page.locator('.crop-thumb')).to_have_count(original_crop_count - 1)
        expect(page.locator('#cropCounter')).to_contain_text('已移除 1')
        page.reload()
        expect(page.locator('.crop-thumb')).to_have_count(original_crop_count - 1)
        expect(page.locator('#cropCounter')).to_contain_text('已移除 1')
        with page.expect_response(lambda r: r.url.endswith('/crops') and r.request.method == 'POST') as crop_response:
            page.get_by_role('button', name='确认裁切并继续训练').click()
        assert crop_response.value.ok
        expect(page.locator('#captionTitle')).to_be_visible(timeout=120000)
        expect(page.get_by_label('自定义触发词')).to_be_visible()
        expect(page.get_by_label('第 1 张英文训练词')).to_be_visible()
        expect(page.get_by_label('第 1 张英文训练词')).not_to_have_value('')
        expect(page.get_by_label('第 1 张中文释义')).not_to_have_value('', timeout=120000)
        expect(page.locator('.caption-score').first).to_be_visible()
        expect(page.locator('.caption-issues').first).to_be_visible()
        expect(page.locator('#captionCounter')).to_contain_text('需检查')
        page.screenshot(path=str(evidence/f'caption-review-{width}.png'), full_page=True)
        with page.expect_response(lambda r: r.url.endswith('/captions') and r.request.method == 'POST') as caption_response:
            page.get_by_role('button', name='确认描述并继续训练').click()
        assert caption_response.value.ok
        expect(page.locator('#percent')).to_have_text('100%', timeout=120000)
        expect(page.get_by_role('link', name='下载标准数据集', exact=True)).to_be_visible()
        page.screenshot(path=str(evidence/f'result-{width}.png'), full_page=True)
        with page.expect_download() as download:
            page.get_by_role('link', name='下载标准数据集', exact=True).click()
        download.value.save_as(str(evidence/f'browser-{width}.zip'))
        # Terminal state must stop polling, including when first response is terminal.
        requests = []
        page.on('request', lambda r: requests.append(r.url))
        page.wait_for_timeout(1800)
        assert not any(url.endswith('/api/jobs/'+job_id) for url in requests)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        context.close()
    # Invalid video must show failure, never completion/download.
    context = browser.new_context()
    page = context.new_page()
    page.goto(os.getenv('VLF_BASE_URL', 'http://127.0.0.1:7860'))
    page.locator('#media').set_input_files({'name':'corrupt.mp4','mimeType':'video/mp4','buffer':b'not a video'})
    page.get_by_role('button', name='开始处理').click()
    expect(page.locator('#resultTitle')).to_have_text('任务失败', timeout=30000)
    expect(page.locator('#downloadBtn')).to_be_hidden()
    page.screenshot(path=str(evidence/'failure.png'), full_page=True)
    assert not errors, errors
    (evidence/'browser-report.json').write_text(json.dumps({'browser':browser.version,
        'viewports':[[1280,900],[390,844]],'page_errors':errors,'status':'passed'},indent=2))
    browser.close()
    print('Browser smoke passed: desktop/mobile crop and caption review, upload, progress, refresh, download, failure, polling, keyboard, overflow')
