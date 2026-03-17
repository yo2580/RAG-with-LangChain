import os

from dotenv import dotenv_values, load_dotenv


DOTENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=DOTENV_PATH, override=False)


def _mask_secret(value: str | None):
    if not value:
        return None
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def key_status(env_key: str):
    dotenv_value = dotenv_values(DOTENV_PATH).get(env_key)
    env_value = os.getenv(env_key)

    return {
        "dotenv_path": DOTENV_PATH,
        "dotenv_has_key": bool(dotenv_value),
        "dotenv_masked": _mask_secret(dotenv_value),
        "env_has_key": bool(env_value),
        "env_masked": _mask_secret(env_value),
        "env_equals_dotenv": (dotenv_value == env_value) if (dotenv_value and env_value) else None,
        "using_env_value": bool(env_value),
    }


def dashscope_key_status():
    return key_status("DASHSCOPE_API_KEY")


def deepseek_key_status():
    return key_status("DEEPSEEK_API_KEY")
