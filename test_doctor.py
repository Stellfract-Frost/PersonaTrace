"""doctor 自检的冒烟测试。"""

from personatrace import doctor


def test_doctor_sqlite(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PERSONA_DB", str(tmp_path / "m.db"))
    rc = doctor.main([])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "重启后读回" in out and "记忆链路正常" in out
    assert (tmp_path / "m.db").exists()


def test_doctor_memory_mode(monkeypatch, capsys):
    monkeypatch.setenv("PERSONA_DB", "off")
    rc = doctor.main([])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "进程内后端" in out


def test_doctor_fails_on_unexpected_memory_fallback(tmp_path, monkeypatch, capsys):
    # A directory cannot be opened as a SQLite database.
    monkeypatch.setenv("PERSONA_DB", str(tmp_path))
    rc = doctor.main([])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "警告" in out
    assert "SQLite backend unavailable" in out


def test_doctor_covers_the_episode_layer(tmp_path, monkeypatch, capsys):
    """只验 belief 内核会让"链路正常"变成假阳性：episode 层必须一起验。"""
    monkeypatch.setenv("PERSONA_DB", str(tmp_path / "m2.db"))
    rc = doctor.main([])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "原始 turn" in out and "[OK  ]" in out
    assert "向量索引" in out and "未配置" in out


def test_doctor_cleans_up_its_probe_turn(tmp_path, monkeypatch, capsys):
    from personatrace.merged_memory import MergedMemory

    db = str(tmp_path / "m3.db")
    monkeypatch.setenv("PERSONA_DB", db)
    assert doctor.main([]) == 0
    capsys.readouterr()
    merged = MergedMemory(user_id="__doctor__", sqlite_path=db)
    try:
        assert merged.episodes.stats()["episodes"] == 0      # 自检数据不留痕
    finally:
        merged.close()


def test_doctor_reindex_reports_missing_configuration(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PERSONA_DB", str(tmp_path / "memory.db"))
    monkeypatch.delenv("PERSONA_EMBEDDING_MODEL", raising=False)
    assert doctor.main(["--reindex"]) == 1
    assert "PERSONA_EMBEDDING_MODEL" in capsys.readouterr().out
