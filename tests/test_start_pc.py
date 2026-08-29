"""PC one-click launcher composition."""

from start_pc import build_process_commands


def test_start_pc_launches_complete_pc_pipeline():
    commands = build_process_commands()

    assert [name for name, _command, _description in commands] == [
        "server.py",
        "pc_client.py",
        "emotion_detector.py",
        "vision_adapter.py",
    ]
    assert [command[1].replace("\\", "/") for _name, command, _description in commands] == [
        "pc/server.py",
        "pc/comm/pc_client.py",
        "pc/vision/emotion_detector.py",
        "pc/vision/vision_adapter.py",
    ]
