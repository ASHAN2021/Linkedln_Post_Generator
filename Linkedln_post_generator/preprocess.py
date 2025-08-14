import json
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from llm_helper import llm


def clean_text(text):
    """Removes invalid surrogate characters from text."""
    return text.encode("utf-8", "ignore").decode("utf-8", "ignore")


def process_posts(row_file_path, processed_file_path="Data/processed_posts.json"):
    enriched_posts = []

    # Load posts
    with open(row_file_path, "r", encoding="utf-8", errors="ignore") as file:
        posts = json.load(file)
        for post in posts:
            metadata = extract_metadata(post["text"])
            post_with_metadata = post | metadata
            enriched_posts.append(post_with_metadata)

    # Get mapping of unified tags
    unified_tags = get_unified_tags(enriched_posts)

    # Replace each post's tags with unified versions
    for post in enriched_posts:
        current_tags = post.get("tags", [])
        new_tags = {unified_tags.get(tag, tag) for tag in current_tags}
        post["tags"] = list(new_tags)

    # Debug print
    for epost in enriched_posts:
        print(epost)

    # Save processed posts
    with open(processed_file_path, encoding="utf-8", mode="w", errors="ignore") as outfile:
        json.dump(enriched_posts, outfile, indent=4, ensure_ascii=False)


def get_unified_tags(posts_with_metadata):
    """Create a dictionary mapping each tag to a unified version (case-insensitive)."""
    unique_tags = set()
    for post in posts_with_metadata:
        unique_tags.update(post.get("tags", []))

    # Example: unify tags by lowercasing
    unified_mapping = {tag: tag.lower() for tag in unique_tags}
    return unified_mapping


def extract_metadata(post):
    template = '''
       You are given a LinkedIn post. You need to extract number of lines, language of the post and tags.
       1. Return a valid JSON. No preamble. 
       2. JSON object should have exactly three keys: line_count, language and tags. 
       3. tags is an array of text tags. Extract maximum two tags.
       4. Language should be English or Hinglish (Hinglish means hindi + english)

       Here is the actual post on which you need to perform this task:  
       {post}
       '''

    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    post = clean_text(post)
    response = chain.invoke(input={"post": post})

    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Content too big. Unable to parse jobs.")
    return res


if __name__ == "__main__":
    process_posts("Data/row_posts.json", "Data/processed_posts.json")
