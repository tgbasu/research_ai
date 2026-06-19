from llm.router import generate


def writer_agent(analysis: str, query: str) -> str:
    """
    Convert analysis into a structured research report
    """

    system_prompt = """
        You are a professional research writer.

        Your job is to:
        - Convert analysis into a clear, structured report
        - Use proper headings and sections
        - Make it readable and professional

        Structure:
        1. Title
        2. Overview
        3. Key Findings
        4. Detailed Insights
        5. Conclusion

        Formatting rules:
        - Use ATX-style headings only: # Title, ## Section, ### Subsection
        - Do NOT use === or --- underlines beneath headings
        - Do NOT use ===, ---, or *** as section dividers
        - Use Markdown formatting for bold, lists, and emphasis
    """

    user_prompt = f"""
        Research Query:
        {query}

        Analysis:
        {analysis}

        Generate a final report.
    """

    response = generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    # Strip setext-style underlines (===... or ---...) that some models emit
    import re
    response = re.sub(r"^[=\-]{3,}\s*$", "", response, flags=re.MULTILINE)

    return response.strip()