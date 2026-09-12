from pathlib import Path
from zipfile import ZipFile

from scripts.build_release import build


def test_release_excludes_runtime_data_and_secrets(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    script_dir = project / 'scripts'
    script_dir.mkdir(parents=True)
    fake_script = script_dir / 'build_release.py'
    fake_script.write_text('')
    (project / 'app.py').write_text('ok')
    (project / '.env').write_text('SECRET=value')
    job = project / 'data/jobs/private'
    job.mkdir(parents=True)
    (job / 'input.mp4').write_bytes(b'private')
    (project / 'data/jobs/.gitkeep').write_text('')
    monkeypatch.setattr('scripts.build_release.__file__', str(fake_script))

    output = tmp_path / 'release.zip'
    build(output)
    with ZipFile(output) as archive:
        names = set(archive.namelist())
    assert 'app.py' in names
    assert 'data/jobs/.gitkeep' in names
    assert '.env' not in names
    assert 'data/jobs/private/input.mp4' not in names
