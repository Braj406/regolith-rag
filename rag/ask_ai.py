"""Send prompts to Google's Gemini AI.

Needs a .env file in the project folder containing GEMINI_API_KEY=your-key
Check that it works with: python -m rag.ask_ai
"""

import base64   # turns an image into text, so it can be sent in a request
import time
from functools import lru_cache

from dotenv import load_dotenv
from google import genai

from rag.errors import RagError, run
from rag.settings import AI_MODEL

TIMEOUT = 60   # seconds to wait for a reply before giving up
WAIT = 60      # seconds to wait after reaching the per-minute limit


@lru_cache   # remembers the result, so we only connect once
def get_client():
    """Return the connection to Gemini, using the API key from .env."""
    load_dotenv()
    try:
        # This library counts its timeout in milliseconds
        return genai.Client(http_options={"timeout": TIMEOUT * 1000})
    except ValueError as error:
        raise RagError("No Gemini API key found. Add GEMINI_API_KEY=your-key to the .env file.") from error


def explain(error):
    """Turn an error from Gemini into a message that says what to do.

    Parameters:
        error: the error the Gemini library raised

    Variables:
        code: the web status code, such as 429, or None if we never got a reply
    """
    code = getattr(error, "status_code", None)
    if code == 429:
        return ("You've reached a Gemini limit. If waiting a few minutes doesn't help, it's the "
                f"daily limit, which resets at midnight Pacific time. Details: {error}")
    if code in (401, 403):
        return f"Gemini didn't accept your API key. Check it in the .env file. Details: {error}"
    if code and code >= 500:
        return "Gemini is busy right now. Try again in a few minutes."
    if code:
        return f"Gemini couldn't handle the request. Details: {error}"
    return f"Couldn't reach Gemini. Check your internet connection. Details: {error}"


def send(content):
    """Send a request, waiting once if we've reached the per-minute limit.

    The Gemini library already retries a few times when Google is busy, so we
    only add the longer wait.

    Parameters:
        content: the text, or the list of text and images, to send

    Returns:
        the text of the answer
    """
    client = get_client()
    for attempt in (1, 2):
        try:
            answer = client.interactions.create(model=AI_MODEL, input=content).output_text
        except Exception as error:   # the library has many error types, so explain() sorts them
            details = str(error).lower().replace("_", "").replace(" ", "")
            if getattr(error, "status_code", None) == 429 and attempt == 1 and "perday" not in details:
                print(f"Reached a Gemini limit. Waiting {WAIT} seconds, then trying once more...")
                time.sleep(WAIT)
                continue
            raise RagError(explain(error)) from error
        if not answer or not answer.strip():
            raise RagError("Gemini sent back an empty answer. Try again.")
        return answer


def ask_ai(prompt):
    """Send a prompt to Gemini and return the text of its answer.

    Parameters:
        prompt: the full message to send
    """
    return send(prompt)


def ask_ai_image(prompt, image_bytes):
    """Send a prompt and a picture to Gemini and return the text of its answer.

    Parameters:
        prompt: the question or instructions
        image_bytes: the contents of a JPEG image
    """
    return send([
        {"type": "text", "text": prompt},
        {
            "type": "image",
            "data": base64.b64encode(image_bytes).decode("utf-8"),
            "mime_type": "image/jpeg",
        },
    ])


def main():
    """Check that the connection to Gemini works."""
    print("Thinking...")
    print(ask_ai("Say hello in five words."))


if __name__ == "__main__":
    run(main)
