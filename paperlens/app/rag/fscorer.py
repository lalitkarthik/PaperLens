import yaml
import re
from langchain_core.messages import HumanMessage
from paperlens.app.utils.chat import invoke_llm_langchain
from paperlens.app.config import config_path
from paperlens.app.config.models import LLAMA_70B

class LikertScorer:
    def __init__(self):
        with config_path("prompts.yaml").open("r", encoding="utf-8") as file:
            self.prompts = yaml.safe_load(file)["scorer_prompts"]

    def score_text(self, text, fact):
        initial_message = self.prompts["initial_message"].format(text=text, fact=fact)
        messages = [HumanMessage(content=initial_message)]
        # Score on 70b, not 8b: the Likert judgement is low-volume (a handful of
        # claims) but quality-critical, and 8b returned unreliable/garbled digits.
        response, i, o = invoke_llm_langchain(messages, model=LLAMA_70B, max_tokens=16)
        content = response[-1].content.strip()
        score_match = re.match(r'^\s*(\d+)', content)
        if score_match:
            score = int(score_match.group(1))
        else:
            numbers = re.findall(r'\d+', content)
            if numbers:
                score = int(numbers[0])
            else:
                score = 0  
        return score, int(i + o)

