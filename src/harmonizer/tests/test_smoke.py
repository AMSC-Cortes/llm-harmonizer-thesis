from harmonizer.config import settings

def test_settings_load():
    assert settings.project_name == "doc-harmonizer"
