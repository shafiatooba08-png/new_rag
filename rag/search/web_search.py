import os

from dotenv import load_dotenv
from tavily import TavilyClient


load_dotenv()


class WebSearch:

    def __init__(self):

        self.client = TavilyClient(
            api_key=os.getenv("TAVILY_API_KEY")
        )


    def search(
        self,
        query,
        max_results=5
    ):

        print("=" * 50)
        print("TAVILY SEARCH QUERY:")
        print(query)
        print("=" * 50)


        response = self.client.search(

            query=query,

            max_results=max_results,

            search_depth="advanced"

        )


        print("=" * 50)
        print("TAVILY RAW RESULTS:")
        
        for item in response.get("results", []):

            print("\nTITLE:")
            print(
                item.get(
                    "title",
                    ""
                )
            )

            print("\nCONTENT PREVIEW:")
            print(
                item.get(
                    "content",
                    ""
                )[:300]
            )

            print("\nURL:")
            print(
                item.get(
                    "url",
                    ""
                )
            )

            print("-" * 50)

        print("=" * 50)


        results = []


        for item in response.get("results", []):

            results.append(
                {
                    "title": item.get(
                        "title",
                        ""
                    ),

                    "content": item.get(
                        "content",
                        ""
                    ),

                    "url": item.get(
                        "url",
                        ""
                    )
                }
            )


        print(
            "TOTAL TAVILY RESULTS:",
            len(results)
        )


        return results