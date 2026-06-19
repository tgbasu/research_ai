import wikipedia # type: ignore[import]
import time
from bs4 import BeautifulSoup as _BeautifulSoup

# Monkey-patch BeautifulSoup to use lxml parser by default
original_BeautifulSoup = _BeautifulSoup

def patched_BeautifulSoup(markup, features=None, **kwargs):
    if features is None:
        features = "lxml"
    return original_BeautifulSoup(markup, features=features, **kwargs)

import bs4
bs4.BeautifulSoup = patched_BeautifulSoup

wikipedia.set_user_agent("ResearchAI/1.0 (research project)")

class WikipediaTool:

    def run(self, query: str, retries=3):
        for attempt in range(retries):
            try:
                return wikipedia.summary(
                    query,
                    sentences=5,
                    #auto_suggest=False
                )
            except Exception as e:
                if attempt < retries - 1:
                    wait = 5 ** attempt
                    print(f"Attempt {attempt + 1} failed, retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    return f"Failed after {retries} attempts: {str(e)}"
        

# tool = WikipediaTool()

# print(
#     tool.run("Tesla Battery Management System")
# )