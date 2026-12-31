"""Send prompts to Google's Gemini AI.

Needs a .env file in this folder containing GEMINI_API_KEY=your_key
"""

from dotenv import load_dotenv
from google import genai

load_dotenv()              # read the API key from .env
client = genai.Client()    # the connection to Gemini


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
        model="gemini-3.5-flash-lite",
        input=prompt,
    )
    return interaction.output_text


if __name__ == "__main__":
    print("Thinking...")
    print(ask_ai("Say hello in five words."))
