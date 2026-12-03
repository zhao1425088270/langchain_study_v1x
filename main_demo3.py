from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from typing import Optional
from pydantic import BaseModel, Field

load_dotenv(override=True)

#
def print_hi():

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()