"""Send prompts to Google's Gemini AI.

Needs a .env file in this folder containing GEMINI_API_KEY=your_key
"""

import base64   # turns an image into text, so it can be sent in a request

from dotenv import load_dotenv
from google import genai

load_dotenv()              # read the API key from .env
client = genai.Client()    # the connection to Gemini
MODEL = "gemini-3.5-flash-lite"


def ask_ai(prompt):
    """Send a prompt to Gemini.

    Parameters:
        prompt: the full message to send

    Variables:
        interaction: Gemini's full reply, including details we don't use

    Returns:
        the text of the answer
    """
    interaction = client.interactions.create(
        model=MODEL,
        input=prompt,
    )
    return interaction.output_text


def ask_ai_image(prompt, image_bytes):
    """Send a prompt and a picture to Gemini.

    Parameters:
        prompt: the question or instructions
        image_bytes: the contents of a JPEG image

    Returns:
        the text of the answer
    """
    interaction = client.interactions.create(
        model=MODEL,
        input=[
            {"type": "text", "text": prompt},
            {
                "type": "image",
                "data": base64.b64encode(image_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            },
        ],
    )
    return interaction.output_text


if __name__ == "__main__":
    print("Thinking...")
    print(ask_ai("Say hello in five words."))
