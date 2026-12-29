import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

http = requests.Session()
retries = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
)
http.mount("https://", HTTPAdapter(max_retries=retries))


def discover_movies(
    genre: str = "",
    language: str = "",
    release_year: int | None = None,
) -> list[dict]:
    url = "https://api.themoviedb.org/3/discover/movie"

    headers = {
        "Authorization": f"Bearer {TMDB_TOKEN}",
        "accept": "application/json",
    }
    params = {
        "include_adult": "false",
        "language": "en-US",
        "sort_by": "popularity.desc",
        "page": 1,
    }

    genre_ids = {
        "action": "28",
        "adventure": "12",
        "animation": "16",
        "comedy": "35",
        "crime": "80",
        "documentary": "99",
        "drama": "18",
        "family": "10751",
        "fantasy": "14",
        "history": "36",
        "horror": "27",
        "music": "10402",
        "mystery": "9648",
        "romance": "10749",
        "science fiction": "878",
        "scifi": "878",
        "thriller": "53",
        "war": "10752",
        "western": "37",
    }

    normalized_genre = genre.lower().strip()
    genre_aliases = {
        "romcom": "romance",
        "romantic comedy": "romance",
        "sci-fi": "science fiction",
        "science-fiction": "science fiction",
    }
    normalized_genre = genre_aliases.get(normalized_genre, normalized_genre)

    if normalized_genre:
        genre_id = genre_ids.get(normalized_genre)
        if genre_id:
            params["with_genres"] = genre_id

    if language:
        language_codes = {
            "english": "en",
            "hindi": "hi",
            "korean": "ko",
            "japanese": "ja",
            "spanish": "es",
            "french": "fr",
        }
        language_code = language_codes.get(language.lower().strip())
        if language_code:
            params["with_original_language"] = language_code

    if release_year:
        params["primary_release_year"] = release_year

    try:
        response = http.get(url, headers=headers, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        return {
            "error": "TMDB is temporarily unavailable.",
            "details": str(error),
        }

    movies = []
    for movie in data.get("results", [])[:5]:
        movies.append(
            {
                "title": movie.get("title"),
                "release_date": movie.get("release_date"),
                "rating": movie.get("vote_average"),
                "overview": movie.get("overview"),
            }
        )

    return movies


tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="discover_movies",
                description="Discover movies using genre, original language, and release year.",
                parameters=types.Schema(
                    type="object",
                    properties={
                        "genre": types.Schema(
                            type="string",
                            description="Genre such as action, comedy, drama, horror, or science fiction.",
                        ),
                        "language": types.Schema(
                            type="string",
                            description="Language such as English, Hindi, Korean, Japanese, Spanish, or French.",
                        ),
                        "release_year": types.Schema(
                            type="integer",
                            description="A specific movie release year.",
                        ),
                    },
                ),
            )
        ]
    )
]


def generate_with_retry(contents, config):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=config,
            )
        except errors.ServerError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def run_agent(user_input: str) -> str:
    messages = [
        types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        )
    ]

    try:
        response = generate_with_retry(
            messages,
            types.GenerateContentConfig(
            system_instruction=(
                "You are a helpful movie recommendation assistant. "
                "Use the discover_movies tool when the user asks for movie recommendations."
            ),
            tools=tools,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
            ),
        )
    except errors.ServerError:
        return "Gemini is temporarily busy (503). Please wait a few seconds and try again."

    function_calls = response.function_calls
    if not function_calls:
        return response.text

    function_call = function_calls[0]
    arguments = dict(function_call.args)

    if function_call.name != "discover_movies":
        return "I could not determine which movie tool to use."

    tool_result = discover_movies(**arguments)

    messages.append(response.candidates[0].content)
    messages.append(
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=function_call.name,
                        response={"result": tool_result},
                    )
                )
            ],
        )
    )

    try:
        final_response = generate_with_retry(
            messages,
            types.GenerateContentConfig(
            system_instruction=(
                "You are a helpful movie recommendation assistant. "
                "Recommend from the provided movies, explain briefly why they fit, "
                "and clearly mention the title, release date, and rating."
            ),
            ),
        )
    except errors.ServerError:
        return "Gemini is temporarily busy (503). Please wait a few seconds and try again."

    return final_response.text


if __name__ == "__main__":
    question = input("What kind of movie do you want to watch? ")
    print(run_agent(question))
