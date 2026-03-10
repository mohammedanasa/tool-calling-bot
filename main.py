import dotenv
import argparse
from helper import run_conversation
import os 
from dotenv import load_dotenv
from google import genai

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
CLIENT = genai.Client(api_key=API_KEY)

def main():
    p = argparse.ArgumentParser(description="AI assistant with file operations")
    p.add_argument("-p", required=True, help="The prompt to send to the AI")
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    
    run_conversation(CLIENT, args.p, model="gemini-3-flash-preview")


if __name__ == "__main__":
    main()