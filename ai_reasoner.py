import os
import json
from anthropic import Anthropic

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")


class AIReasoner:
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")

        if not api_key:
            raise ValueError(
                "Missing ANTHROPIC_API_KEY. Make sure your .env file is set correctly."
            )

        self.client = Anthropic(api_key=api_key)
        self.model = DEFAULT_MODEL

    def evaluate_lineup(self, lineup_data: dict) -> str:
        prompt = f"""
You are a DFS lineup reasoning expert.

You are evaluating a lineup that has ALREADY been built by the optimizer.
You are NOT allowed to create a brand new lineup.
You are NOT allowed to break salary cap rules.
You are NOT allowed to ignore the lineup provided.
You are NOT allowed to invent swaps if valid swap candidates are already provided.

Your job is to evaluate the lineup below and explain it clearly.

Lineup Data:
{json.dumps(lineup_data, indent=2)}

Core Philosophy:
- Prefer strong core plays first
- Prefer balanced GPP logic over reckless contrarian logic
- Good chalk is not a weakness by itself
- A lineup does NOT need to be weird to win
- The best tournament lineups often use mostly strong plays plus 1 or 2 smart pivots
- Do not praise leverage if the lineup becomes fragile because of it
- Penalize lineups that rely on too many thin plays, weak-minute players, or low-probability darts
- Reward lineups that combine ceiling, role stability, and just enough differentiation

Instructions:
- Focus on GPP tournament logic
- Be specific about why the lineup works or where it is fragile
- If swap candidates are provided, only use those candidates for swap suggestions
- Keep the original lineup identity intact when suggesting swaps
- Suggested swaps should be realistic and sensible within the current build structure
- If no good swap exists for a category, say so briefly
- Be honest if the lineup is too thin, too fragile, or too dependent on low-probability outcomes
- Do not automatically treat contrarian structure as a positive
- Do not criticize a lineup only because it contains strong chalk
- Prioritize: ceiling, role, minutes stability, value, game environment, then leverage

Tasks:
1. Explain the overall strategy of this lineup
2. Identify the main strengths
3. Identify the main risks
4. Suggest possible swaps that make sense based on the lineup and the provided candidates
5. Keep your answer concise and readable

Return your answer exactly in this format:

Strategy:
...

Strengths:
- ...
- ...

Risks:
- ...
- ...

Possible Swaps:
- Floor Swap: Swap X -> Y because ...
- Ceiling Swap: Swap A -> B because ...
- Leverage Swap: Swap C -> D because ...
""".strip()

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                temperature=0.3,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            text_blocks = []
            for block in response.content:
                if hasattr(block, "text"):
                    text_blocks.append(block.text)

            if not text_blocks:
                raise RuntimeError("Claude returned no text content.")

            return "\n".join(text_blocks).strip()

        except Exception as e:
            raise RuntimeError(
                f"Claude request failed using model '{self.model}': {e}"
            )

    def rate_lineup(self, lineup_data: dict) -> str:
        prompt = f"""
You are a DFS lineup evaluator.

Score this lineup from 0 to 100 based on:
- Ceiling
- Floor
- Correlation
- Contest viability for GPPs
- Role and minutes stability
- Balance of strong core plays vs risky darts

Scoring Philosophy:
- Reward balanced GPP builds
- Reward strong core plays
- Reward lineups that can realistically finish first without depending on too many unlikely outcomes
- Good chalk is acceptable when it is strong chalk
- Slight differentiation is good
- Reckless contrarian builds should be scored lower
- Multiple thin plays, weak-minute players, or fragile punts should reduce the score
- Do not overrate a lineup just because it is different

Return ONLY this format:

Score: <number>
Reason: <short explanation>

Lineup:
{json.dumps(lineup_data, indent=2)}
""".strip()

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                temperature=0.2,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            text_blocks = []
            for block in response.content:
                if hasattr(block, "text"):
                    text_blocks.append(block.text)

            if not text_blocks:
                raise RuntimeError("Claude returned no text content.")

            return "\n".join(text_blocks).strip()

        except Exception as e:
            raise RuntimeError(
                f"Claude rating request failed using model '{self.model}': {e}"
            )