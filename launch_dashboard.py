"""Launch the local dashboard from a source checkout or a PyInstaller bundle."""
from pathlib import Path

import model  # Include the application model in PyInstaller's dependency scan.
from streamlit.web.bootstrap import run


def main():
    app_file = Path(__file__).with_name("app.py")
    run(str(app_file), False, [], {
        "server.address": "127.0.0.1",
        "server.port": 8501,
        "server.headless": True,
        "browser.gatherUsageStats": False,
        "server.fileWatcherType": "none",
    })


if __name__ == "__main__":
    main()
