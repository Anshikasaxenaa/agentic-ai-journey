import os 
from dotenv import load_dotenv
import requests
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

NEWS_API_KEY = os.getenv("NEWS_API_KEY")

def get_latest_news(query:str):
    url = "https://newsapi.org/v2/everything"

    params = {
        "q": query,
        "apiKey": NEWS_API_KEY,
        "sortBy": "publishedAt",
        "language": "en",
        "pagesize": 3
    }

    response = requests.get(url, params = params)

    data = response.json()

    articles = data.get("articles", [])

    if not articles:
        return "No news found"

    results = []

    for article in articles:
        results.append({
            "title": article["title"],
            "source": article["source"]["name"],
            "url": article["url"]
        })

    return results

tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_latest_news",
                description="Get latest news articles based on a query",
                parameters=types.Schema(
                    type="object",
                    properties={
                        "query": types.Schema(
                            type="string",
                            description="Search term like Tesla, AI, etc.",
                        )
                    },
                    required=["query"],
                ),
            )
        ]
    )
]


def run_agent(user_input):

    messages = [
        types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        )
    ]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful AI agent",
            tools=tools,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
        ),
    )

    function_calls = response.function_calls

    if function_calls:
        function_call = function_calls[0]
        function_name = function_call.name
        arguments = dict(function_call.args)

        if function_name == "get_latest_news":
            tool_result = get_latest_news(arguments["query"])

        messages.append(response.candidates[0].content)
        messages.append(
            types.Content(
                role="tool",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=function_name,
                            response={"result": tool_result},
                        )
                    )
                ],
            )
        )

        final_response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction="You are a helpful AI agent",
            ),
        )

        return final_response.text

    return response.text

print("Test 1")

response1 = run_agent("Explain what machine is in 3 sentences")

print(response1)

