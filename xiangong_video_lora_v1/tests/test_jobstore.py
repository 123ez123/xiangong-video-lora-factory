from app.jobs import Job


def test_job_defaults():
    j = Job(id="abc", mode="style", name="demo", video_filename="input.mp4")
    assert j.status == "queued"
    assert j.progress == 0
