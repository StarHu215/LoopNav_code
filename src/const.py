import os

# about habitat scene
INVALID_SCENE_ID = []

# about chatgpt api
END_POINT = os.getenv("LOOPNAV_VLM_URL", "http://localhost:8000/v1")
OPENAI_KEY = os.getenv("LOOPNAV_VLM_KEY", "EMPTY")
